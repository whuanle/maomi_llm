namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegLinuxElf
{
    internal static ElfImage Parse(byte[] bytes)
    {
        Require(bytes.Length >= 64 &&
            bytes[0] == 0x7f && bytes[1] == (byte)'E' &&
            bytes[2] == (byte)'L' && bytes[3] == (byte)'F', "elf header");
        Require(bytes[4] == 2 && bytes[5] == 1 && bytes[6] == 1, "elf identity");
        Require(ReadUInt16(bytes, 16) == 3 && ReadUInt16(bytes, 18) == 62, "elf architecture");
        Require(ReadUInt16(bytes, 52) == 64 && ReadUInt16(bytes, 54) == 56, "elf headers");

        int programOffset = checked((int)ReadUInt64(bytes, 32));
        int programCount = ReadUInt16(bytes, 56);
        int sectionOffset = checked((int)ReadUInt64(bytes, 40));
        int sectionEntrySize = ReadUInt16(bytes, 58);
        int sectionCount = ReadUInt16(bytes, 60);
        Require(programCount > 0 && programCount <= 65_535 &&
            programOffset + (programCount * 56L) <= bytes.Length, "program headers");
        Require(sectionEntrySize == 64 && sectionCount > 0 &&
            sectionOffset + (sectionCount * 64L) <= bytes.Length, "section headers");

        var programs = new ElfSegment[programCount];
        for (int index = 0; index < programCount; index++)
        {
            int offset = programOffset + (index * 56);
            programs[index] = new ElfSegment(
                ReadUInt32(bytes, offset),
                checked((int)ReadUInt64(bytes, offset + 8)),
                ReadUInt64(bytes, offset + 16),
                checked((int)ReadUInt64(bytes, offset + 32)),
                checked((int)ReadUInt64(bytes, offset + 40)));
        }

        var sections = new ElfSection[sectionCount];
        for (int index = 0; index < sectionCount; index++)
        {
            int offset = sectionOffset + (index * 64);
            sections[index] = new ElfSection(
                ReadUInt32(bytes, offset + 4),
                checked((int)ReadUInt64(bytes, offset + 24)),
                checked((int)ReadUInt64(bytes, offset + 32)),
                ReadUInt32(bytes, offset + 40),
                checked((int)ReadUInt64(bytes, offset + 56)));
        }

        ElfSegment dynamic = programs.Single(segment => segment.Type == 2);
        ulong stringAddress = 0;
        ulong stringLength = 0;
        ulong symbolEntrySize = 0;
        ulong sonameOffset = 0;
        var neededOffsets = new List<ulong>();
        for (int offset = dynamic.Offset;
            offset + 16 <= dynamic.Offset + dynamic.FileSize;
            offset += 16)
        {
            long tag = ReadInt64(bytes, offset);
            ulong value = ReadUInt64(bytes, offset + 8);
            if (tag == 0)
                break;
            if (tag == 1)
                neededOffsets.Add(value);
            else if (tag == 5)
                stringAddress = value;
            else if (tag == 10)
                stringLength = value;
            else if (tag == 11)
                symbolEntrySize = value;
            else if (tag == 14)
                sonameOffset = value;
        }

        Require(stringAddress != 0 && stringLength > 0 && stringLength <= int.MaxValue &&
            sonameOffset < stringLength && neededOffsets.All(offset => offset < stringLength) &&
            symbolEntrySize == 24, "dynamic metadata");
        int stringOffset = VirtualAddressToOffset(bytes, programs, stringAddress, (int)stringLength);
        string soname = ReadAscii(bytes, stringOffset + checked((int)sonameOffset));
        string[] needed = neededOffsets
            .Select(offset => ReadAscii(bytes, stringOffset + checked((int)offset)))
            .ToArray();

        var exports = new HashSet<string>(StringComparer.Ordinal);
        for (int sectionIndex = 0; sectionIndex < sections.Length; sectionIndex++)
        {
            ElfSection dynamicSymbols = sections[sectionIndex];
            if (dynamicSymbols.Type != 11)
                continue;
            Require(dynamicSymbols.EntrySize == 24 && dynamicSymbols.Link < sections.Length &&
                dynamicSymbols.Size % 24 == 0, "dynamic symbols");
            ElfSection strings = sections[checked((int)dynamicSymbols.Link)];
            ElfSection versions = sections.Single(section =>
                section.Type == 0x6fffffff && section.Link == (uint)sectionIndex);
            Require(strings.Type == 3 && strings.Offset >= 0 &&
                strings.Offset + (long)strings.Size <= bytes.Length, "symbol strings");
            Require(dynamicSymbols.Offset >= 0 &&
                dynamicSymbols.Offset + (long)dynamicSymbols.Size <= bytes.Length, "symbols");
            Require(versions.Offset >= 0 && versions.EntrySize == 2 &&
                versions.Size == (dynamicSymbols.Size / 24) * 2 &&
                versions.Offset + (long)versions.Size <= bytes.Length, "symbol versions");
            for (int offset = dynamicSymbols.Offset;
                offset < dynamicSymbols.Offset + dynamicSymbols.Size;
                offset += 24)
            {
                int symbolIndex = (offset - dynamicSymbols.Offset) / 24;
                uint nameOffset = ReadUInt32(bytes, offset);
                int info = bytes[offset + 4];
                ushort symbolSectionIndex = ReadUInt16(bytes, offset + 6);
                int binding = info >> 4;
                int version = ReadUInt16(bytes, versions.Offset + (symbolIndex * 2)) & 0x7fff;
                if (nameOffset == 0 || symbolSectionIndex == 0 || version == 0 ||
                    (binding != 1 && binding != 2))
                    continue;
                Require(nameOffset < strings.Size, "symbol name");
                exports.Add(ReadAscii(bytes, strings.Offset + checked((int)nameOffset)));
            }
        }

        Require(exports.Count > 0, "exports");
        return new ElfImage(soname, needed, exports);
    }

    private static int VirtualAddressToOffset(
        byte[] bytes,
        IReadOnlyList<ElfSegment> segments,
        ulong address,
        int length)
    {
        foreach (ElfSegment segment in segments)
        {
            if (segment.Type != 1 || address < segment.VirtualAddress)
                continue;
            ulong delta = address - segment.VirtualAddress;
            if (delta > (ulong)segment.FileSize ||
                (ulong)length > (ulong)segment.FileSize - delta)
                continue;
            long offset = segment.Offset + (long)delta;
            Require(offset >= 0 && offset + length <= bytes.Length, "virtual address");
            return checked((int)offset);
        }

        throw new InvalidDataException("virtual address");
    }

    private static string ReadAscii(byte[] bytes, int offset)
    {
        Require((uint)offset < (uint)bytes.Length, "string");
        int length = 0;
        while (offset + length < bytes.Length && bytes[offset + length] != 0 && length < 4096)
            length++;
        Require(length < 4096 && offset + length < bytes.Length, "string terminator");
        return System.Text.Encoding.ASCII.GetString(bytes, offset, length);
    }

    private static ushort ReadUInt16(byte[] bytes, int offset)
    {
        Require((uint)offset <= bytes.Length - 2, "bounds");
        return (ushort)(bytes[offset] | (bytes[offset + 1] << 8));
    }

    private static uint ReadUInt32(byte[] bytes, int offset)
    {
        Require((uint)offset <= bytes.Length - 4, "bounds");
        return (uint)(bytes[offset] |
            (bytes[offset + 1] << 8) |
            (bytes[offset + 2] << 16) |
            (bytes[offset + 3] << 24));
    }

    private static long ReadInt64(byte[] bytes, int offset) =>
        unchecked((long)ReadUInt64(bytes, offset));

    private static ulong ReadUInt64(byte[] bytes, int offset) =>
        ReadUInt32(bytes, offset) | ((ulong)ReadUInt32(bytes, offset + 4) << 32);

    private static void Require(bool condition, string reason)
    {
        if (!condition)
            throw new InvalidDataException(reason);
    }

    internal sealed record ElfImage(
        string Soname,
        string[] Needed,
        HashSet<string> Exports);

    private readonly record struct ElfSegment(
        uint Type,
        int Offset,
        ulong VirtualAddress,
        int FileSize,
        int MemorySize);

    private readonly record struct ElfSection(
        uint Type,
        int Offset,
        int Size,
        uint Link,
        int EntrySize);
}
