// parakeet-bpe.h - SentencePiece BPE merging, without the vocabulary file.
//
// Start from single UTF-8 characters and keep merging the adjacent pair whose
// concatenation is a piece, best piece first, leftmost on a tie. `piece_id`
// maps a string to its id, or to a negative value when it is not a piece; the
// lowest id is the best piece (a SentencePiece BPE vocabulary is stored in
// merge order, with falling scores).
//
// The candidate pairs sit in a priority queue, so a text of n characters takes
// O(n log n) lookups instead of the O(n^2) of rescanning every pair after each
// merge. The result is the same: a queued pair whose sides have changed since
// it was queued is dropped when it comes up.

#pragma once

#include <algorithm>
#include <cstddef>
#include <queue>
#include <string>
#include <vector>

namespace parakeet_bpe {

inline size_t utf8_len(unsigned char c) {
    if ((c & 0x80) == 0x00) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

template <typename PieceId>
std::vector<std::string> merge(const std::string & text, PieceId piece_id) {
    struct Symbol {
        size_t start;
        size_t len;  // 0 once merged into the symbol on its left
        int    prev;
        int    next;
    };

    std::vector<Symbol> symbols;
    for (size_t i = 0; i < text.size();) {
        const size_t len = std::min(utf8_len(static_cast<unsigned char>(text[i])), text.size() - i);
        const int    k   = static_cast<int>(symbols.size());
        Symbol s = { i, len, k - 1, -1 };
        symbols.push_back(s);
        if (k > 0) {
            symbols[k - 1].next = k;
        }
        i += len;
    }

    struct Pair {
        int    id;
        int    left;
        int    right;
        size_t len;  // the two sides' combined length when queued
    };
    struct Worse {
        bool operator()(const Pair & a, const Pair & b) const {
            return a.id != b.id ? a.id > b.id : a.left > b.left;
        }
    };
    std::priority_queue<Pair, std::vector<Pair>, Worse> queue;

    const auto try_add = [&](int left, int right) {
        if (left < 0 || right < 0) {
            return;
        }
        const size_t len = symbols[left].len + symbols[right].len;
        const int    id  = piece_id(text.substr(symbols[left].start, len));
        if (id >= 0) {
            Pair p = { id, left, right, len };
            queue.push(p);
        }
    };

    for (int k = 0; k + 1 < static_cast<int>(symbols.size()); ++k) {
        try_add(k, k + 1);
    }

    while (!queue.empty()) {
        const Pair p = queue.top();
        queue.pop();

        Symbol & l = symbols[p.left];
        Symbol & r = symbols[p.right];
        // Stale: one side was merged away, or grew, after the pair was queued.
        if (l.len == 0 || r.len == 0 || l.next != p.right || l.len + r.len != p.len) {
            continue;
        }

        l.len += r.len;
        r.len  = 0;
        l.next = r.next;
        if (r.next >= 0) {
            symbols[r.next].prev = p.left;
        }

        try_add(l.prev, p.left);
        try_add(p.left, l.next);
    }

    std::vector<std::string> out;
    for (int k = symbols.empty() ? -1 : 0; k >= 0; k = symbols[k].next) {
        out.push_back(text.substr(symbols[k].start, symbols[k].len));
    }
    return out;
}

}  // namespace parakeet_bpe
