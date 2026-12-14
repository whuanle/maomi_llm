"""Owned full Rust-derived NFC qualification; ranks are relative canonical classes."""
if not __debug__:
    raise RuntimeError("Index qualification rejects optimized Python before task I/O")
from common import *
import random
from tokenizers.normalizers import NFD, NFC

def derive(out):
    nfd, nfc = NFD().normalize_str, NFC().normalize_str
    scalars = [point for point in range(0x110000) if not 0xD800 <= point <= 0xDFFF]
    decompositions = {}
    stable = []
    for point in scalars:
        char = chr(point)
        expanded = nfd(char)
        if expanded == char:
            stable.append(point)
        elif not 0xAC00 <= point < 0xAC00 + 11172:
            decompositions[point] = list(map(ord, expanded))
    print("non-Hangul decompositions", len(decompositions), "stable scalars", len(stable))

    # Two separated nonzero classes distinguish a starter from every nonzero class.
    low, high = 0x0334, 0x0345
    if nfd("A" + chr(high) + chr(low)) != "A" + chr(low) + chr(high):
        raise ValueError("Unexpected reference class seeds")
    nonzero = []
    for start in range(0, len(stable), 4096):
        batch = stable[start:start + 4096]
        probes = ["A" + chr(point) + chr(low) + "#A" + chr(high) + chr(point) + "#" for point in batch]
        actual = nfd("".join(probes))
        if len(actual) != 8 * len(batch):
            raise ValueError("Stable scalar changed NFD length")
        for index, point in enumerate(batch):
            if actual[index * 8:(index + 1) * 8] != probes[index]:
                nonzero.append(point)
    print("nonzero stable combining scalars", len(nonzero))


    def compare(first, second):
        left = "A" + chr(first) + chr(second)
        right = "A" + chr(second) + chr(first)
        a, b = nfd(left), nfd(right)
        if a == right and first != second:
            if b != right:
                raise ValueError("Inconsistent canonical order")
            return 1
        if a != left:
            raise ValueError("Unexpected NFD pair transformation")
        if b == left and first != second:
            return -1
        if b != right:
            raise ValueError("Unexpected reverse NFD transformation")
        return 0


    groups = []
    for point in nonzero:
        begin, end = 0, len(groups)
        while begin < end:
            middle = (begin + end) // 2
            relation = compare(point, groups[middle][0])
            if relation == 0:
                groups[middle].append(point)
                break
            if relation < 0:
                end = middle
            else:
                begin = middle + 1
        else:
            groups.insert(begin, [point])
    classes = {point: index + 1 for index, group in enumerate(groups) for point in group}
    print("ordered nonzero canonical classes", len(groups))

    pairs = {}
    for point, expanded in decompositions.items():
        if len(expanded) < 2 or nfc(chr(point)) != chr(point):
            continue
        previous = chr(expanded[0])
        for next_point in expanded[1:]:
            combined = nfc(previous + chr(next_point))
            if len(previous) != 1 or len(combined) != 1:
                raise ValueError("Expected a canonical composition chain")
            key = (ord(previous), next_point)
            value = ord(combined)
            if key in pairs and pairs[key] != value:
                raise ValueError("Ambiguous canonical composition")
            pairs[key] = value
            previous = combined
    print("non-Hangul composition pairs", len(pairs))


    def decompose(point):
        if 0xAC00 <= point < 0xAC00 + 11172:
            index = point - 0xAC00
            result = [0x1100 + index // 588, 0x1161 + index % 588 // 28]
            if index % 28:
                result.append(0x11A7 + index % 28)
            return result
        return decompositions.get(point, [point])


    def compose(first, second):
        if 0x1100 <= first < 0x1100 + 19 and 0x1161 <= second < 0x1161 + 21:
            return 0xAC00 + ((first - 0x1100) * 21 + second - 0x1161) * 28
        if 0xAC00 <= first < 0xAC00 + 11172 and (first - 0xAC00) % 28 == 0 and 0x11A7 < second < 0x11A7 + 28:
            return first + second - 0x11A7
        return pairs.get((first, second))


    def normalize(text):
        ordered, segment = [], []
        for char in text:
            for point in decompose(ord(char)):
                rank = classes.get(point, 0)
                if rank == 0:
                    ordered.extend(item[1] for item in sorted(segment, key=lambda item: item[0]))
                    segment.clear()
                    ordered.append(point)
                else:
                    segment.append((rank, point))
        ordered.extend(item[1] for item in sorted(segment, key=lambda item: item[0]))
        result, starter, last_class = [], -1, 0
        for point in ordered:
            rank = classes.get(point, 0)
            combined = compose(result[starter], point) if starter >= 0 and (last_class < rank or last_class == 0) else None
            if combined is not None:
                result[starter] = combined
            else:
                if rank == 0:
                    starter = len(result)
                result.append(point)
                last_class = rank
        return "".join(map(chr, result))


    for point in scalars:
        text = chr(point)
        if normalize(text) != nfc(text):
            raise ValueError(f"Single-scalar NFC mismatch U+{point:X}")
    print("PASS all", len(scalars), "single-scalar NFC probes")

    rng = random.Random(34926)
    pool = nonzero + list(decompositions) + list(range(0x1100, 0x1200)) + list(range(0xAC00, 0xAC60)) + list(range(128)) + [0x1F642, 0x20000]
    random_cases = 10000
    for index in range(random_cases):
        text = "".join(chr(rng.choice(pool)) for _ in range(rng.randrange(33)))
        if normalize(text) != nfc(text):
            raise ValueError(f"Sequence NFC mismatch case {index}: {text!r}")
    print("PASS", random_cases, "mixed reordering/composition/Hangul sequences")


    record = dict(decompositions={str(k):v for k,v in decompositions.items()},
                  combiningClassRanks={str(k):v for k,v in sorted(classes.items())},
                  compositionPairs=[[a,b,c] for (a,b),c in sorted(pairs.items())],
                  scalarCount=len(scalars),sequenceTests=random_cases,randomSeed=34926,
                  nonzeroClassGroups=len(groups),rankMeaning="relative order/equality, not numeric CCC",
                  hangulComposition="algorithmic Hangul SBase AC00 LBase1100 VBase1161 TBase11A7 counts19/21/28",
                  normalizationWorkBound="stable sort per nonstarter segment; future C# must avoid insertion-sort quadratic behavior")
    # A canonical decomposition upper bound covers composition/reordering in every
    # sequence: neither can increase the UTF8 byte count beyond full NFD bytes.
    expansion = [(len(''.join(map(chr,decompose(p))).encode('utf8'))/len(chr(p).encode('utf8')),p) for p in scalars]
    ratio,point = max(expansion)
    require(ratio == 3,"Unexpected normalization expansion ceiling")
    require(all(len(chr(value).encode('utf8')) <= len(chr(a).encode('utf8'))+len(chr(b).encode('utf8')) for (a,b),value in pairs.items()),"Composition byte monotonicity")
    record["nfdUtf8ExpansionUpperBound"] = ratio
    record["nfdLargestRatioScalar"] = point
    nfc_ratio,nfc_point = max((len(nfc(chr(p)).encode('utf8'))/len(chr(p).encode('utf8')),p) for p in scalars)
    witness = chr(nfc_point)*(65536//len(chr(nfc_point).encode('utf8')))
    record["maximumSingleScalarNfcUtf8ExpansionRatio"] = nfc_ratio
    record["rawBoundWitness"] = dict(scalar=nfc_point,rawBytes=len(witness.encode('utf8')),normalizedBytes=len(nfc(witness).encode('utf8')))
    require(len(nfc(witness).encode('utf8')) == 196608,"Reachable NFC ceiling witness")
    record["exactMaximumNfcBytesUnderRaw65536"] = 196608
    record["normalizedBoundExplanation"] = "Every scalar NFD expansion<=3 per UTF8 byte; all table compositions and algorithmic Hangul compositions do not increase component-byte totals. Thus every raw<=65536 sequence has NFC<=196608. Repeated U+1D1C0 achieves196608 exactly, so the independent262144 normalized ceiling is unreachable inside the raw bound. No fabricated normalized-overflow fixture."
    dump(out/"nfc-tables.json",record)
    return record,normalize
