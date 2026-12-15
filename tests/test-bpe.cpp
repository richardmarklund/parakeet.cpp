// SentencePiece BPE merging (parakeet-bpe.h) against a toy vocabulary, no
// model: a few hand-checked splits, then random texts compared with the plain
// O(n^2) loop that rescans every pair after each merge.

#include "parakeet-bpe.h"

#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using Vocab = std::map<std::string, int>;

int g_failures = 0;

int lookup(const Vocab & vocab, const std::string & piece) {
    const auto it = vocab.find(piece);
    return it == vocab.end() ? -1 : it->second;
}

// The reference: merge the best (lowest id) adjacent pair, leftmost on a tie,
// rescanning all pairs each time.
std::vector<std::string> merge_slow(const Vocab & vocab, const std::string & text) {
    std::vector<std::string> symbols;
    for (size_t i = 0; i < text.size();) {
        const size_t len = std::min(parakeet_bpe::utf8_len(static_cast<unsigned char>(text[i])), text.size() - i);
        symbols.push_back(text.substr(i, len));
        i += len;
    }
    while (symbols.size() > 1) {
        int best    = -1;
        int best_id = 0;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const int id = lookup(vocab, symbols[i] + symbols[i + 1]);
            if (id >= 0 && (best < 0 || id < best_id)) {
                best    = static_cast<int>(i);
                best_id = id;
            }
        }
        if (best < 0) {
            break;
        }
        symbols[best] += symbols[best + 1];
        symbols.erase(symbols.begin() + best + 1);
    }
    return symbols;
}

std::vector<std::string> merge(const Vocab & vocab, const std::string & text) {
    return parakeet_bpe::merge(text, [&vocab](const std::string & piece) { return lookup(vocab, piece); });
}

std::string join(const std::vector<std::string> & pieces) {
    std::string out;
    for (size_t i = 0; i < pieces.size(); ++i) {
        out += (i ? " " : "") + pieces[i];
    }
    return out;
}

void expect(const char * what, const std::vector<std::string> & got, const std::string & expected) {
    if (join(got) != expected) {
        std::fprintf(stderr, "FAIL %s: got '%s', expected '%s'\n", what, join(got).c_str(), expected.c_str());
        ++g_failures;
    }
}

}  // namespace

int main() {
    const std::string sp = "\xE2\x96\x81";  // ▁

    {
        // "▁tänd": longest match would take "▁tän"; BPE merges "än" first.
        Vocab v;
        v["än"]       = 1;
        v[sp + "t"]   = 2;
        v["änd"]      = 3;
        v[sp + "tän"] = 4;
        v[sp + "t" + "änd"] = 9;
        expect("merge order beats length", merge(v, sp + "tänd"), sp + "t" + "änd");
    }
    {
        Vocab v;
        v["aa"] = 1;
        expect("leftmost on a tie", merge(v, "aaa"), "aa a");
        expect("repeats", merge(v, "aaaa"), "aa aa");
    }
    {
        Vocab v;
        v["ab"] = 2;
        v["bc"] = 1;
        expect("best pair first", merge(v, "abc"), "a bc");
    }
    {
        Vocab v;
        expect("empty", merge(v, ""), "");
        expect("nothing to merge", merge(v, "xyz"), "x y z");
        expect("cut UTF-8 kept whole", merge(v, "x\xC3"), "x \xC3");
    }

    // Random texts over a small alphabet with multi-byte letters, against a
    // vocabulary of random pieces built from pairs of what already exists.
    std::mt19937 rng(42);
    const std::vector<std::string> alphabet = { "a", "b", "c", "ä", "ö", sp };
    for (int round = 0; round < 200; ++round) {
        Vocab v;
        std::vector<std::string> pieces = alphabet;
        const int n_pieces = 5 + static_cast<int>(rng() % 60);
        for (int id = 0; id < n_pieces; ++id) {
            const std::string p = pieces[rng() % pieces.size()] + pieces[rng() % pieces.size()];
            if (v.emplace(p, id).second) {
                pieces.push_back(p);
            }
        }
        for (int k = 0; k < 20; ++k) {
            std::string text;
            const int len = static_cast<int>(rng() % 40);
            for (int i = 0; i < len; ++i) {
                text += alphabet[rng() % alphabet.size()];
            }
            const std::vector<std::string> slow = merge_slow(v, text);
            const std::vector<std::string> fast = merge(v, text);
            if (slow != fast) {
                std::fprintf(stderr, "FAIL random round %d: '%s' gave '%s', expected '%s'\n", round, text.c_str(),
                             join(fast).c_str(), join(slow).c_str());
                ++g_failures;
            }
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "bpe: %d failures\n", g_failures);
        return 1;
    }
    std::printf("bpe: ok\n");
    return 0;
}
