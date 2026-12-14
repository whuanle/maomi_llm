namespace Maomi.LLM.Runtime.BM25;

// Original published Porter suffix rules, implemented here without a stemming package.
// Reference: https://snowballstem.org/algorithms/porter/stemmer.html
internal static class Bm25EnglishStemmer
{
    internal static string Stem(string word)
    {
        if (word.Length == 0) return word;
        if (word.EndsWith("sses", StringComparison.Ordinal)) word = word[..^2];
        else if (word.EndsWith("ies", StringComparison.Ordinal)) word = word[..^2];
        else if (!word.EndsWith("ss", StringComparison.Ordinal) && word.EndsWith('s')) word = word[..^1];

        if (word.EndsWith("eed", StringComparison.Ordinal))
        { if (Measure(word[..^3]) > 0) word = word[..^1]; }
        else
        {
            string? reduced = word.EndsWith("ed", StringComparison.Ordinal) ? word[..^2] :
                word.EndsWith("ing", StringComparison.Ordinal) ? word[..^3] : null;
            if (reduced is not null && HasVowel(reduced))
            {
                word = reduced;
                if (word.EndsWith("at", StringComparison.Ordinal) || word.EndsWith("bl", StringComparison.Ordinal) || word.EndsWith("iz", StringComparison.Ordinal)) word += "e";
                else if (DoubleConsonant(word) && word[^1] is not ('l' or 's' or 'z')) word = word[..^1];
                else if (Measure(word) == 1 && Cvc(word)) word += "e";
            }
        }
        if (word.EndsWith('y') && HasVowel(word[..^1])) word = word[..^1] + "i";
        word = Replace(word, Step2);
        word = Replace(word, Step3);
        foreach (string suffix in Step4)
        {
            if (!word.EndsWith(suffix, StringComparison.Ordinal)) continue;
            string stem = word[..^suffix.Length];
            if (Measure(stem) > 1 && (suffix != "ion" || (stem.Length > 0 && stem[^1] is 's' or 't'))) word = stem;
            break;
        }
        if (word.EndsWith('e'))
        {
            string stem = word[..^1]; int m = Measure(stem);
            if (m > 1 || (m == 1 && !Cvc(stem))) word = stem;
        }
        if (word.EndsWith("ll", StringComparison.Ordinal) && Measure(word) > 1) word = word[..^1];
        return word;
    }

    private static readonly (string From, string To)[] Step2 =
    [
        ("ational", "ate"), ("ization", "ize"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
        ("tional", "tion"), ("biliti", "ble"),
        ("entli", "ent"), ("ation", "ate"), ("alism", "al"), ("aliti", "al"), ("ousli", "ous"), ("iviti", "ive"),
        ("enci", "ence"), ("anci", "ance"), ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("ator", "ate"), ("eli", "e")
    ];
    private static readonly (string From, string To)[] Step3 =
        [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ness", ""), ("ful", "")];
    private static readonly string[] Step4 =
        ["ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ion", "ism", "ate", "iti", "ous", "ive", "ize", "al", "er", "ic", "ou"];

    private static string Replace(string word, (string From, string To)[] rules)
    {
        foreach (var (from, to) in rules)
            if (word.EndsWith(from, StringComparison.Ordinal)) return Measure(word[..^from.Length]) > 0 ? word[..^from.Length] + to : word;
        return word;
    }
    private static bool Consonant(string word, int i) => word[i] switch
    { 'a' or 'e' or 'i' or 'o' or 'u' => false, 'y' => i == 0 || !Consonant(word, i - 1), _ => true };
    private static int Measure(string word)
    {
        int m = 0; bool previousVowel = false;
        for (int i = 0; i < word.Length; i++)
        { bool vowel = !Consonant(word, i); if (previousVowel && !vowel) m++; previousVowel = vowel; }
        return m;
    }
    private static bool HasVowel(string word)
    { for (int i = 0; i < word.Length; i++) if (!Consonant(word, i)) return true; return false; }
    private static bool DoubleConsonant(string word) => word.Length >= 2 && word[^1] == word[^2] && Consonant(word, word.Length - 1);
    private static bool Cvc(string word) => word.Length >= 3 && Consonant(word, word.Length - 1) &&
        !Consonant(word, word.Length - 2) && Consonant(word, word.Length - 3) && word[^1] is not ('w' or 'x' or 'y');
}
