// The transcriber's peak-pick decode on hand-made activation maps, and the grouper's decode on hand-made predictions.
// No weights needed.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "grouper/decode.hpp"
#include "transcriber/decode.hpp"

namespace
{
constexpr int T = 200, L = 88;
constexpr double HOP = 0.02; // s per frame

struct Maps {
    std::vector<float> on = std::vector<float>(T * L, 0.0f);
    std::vector<float> fr = std::vector<float>(T * L, 0.0f);
    std::vector<float> off = std::vector<float>(T * L, 0.0f);

    /** A clean note on lane `lane` from frame t0 to frame t1 (the offset peak on t1). */
    void note(int lane, int t0, int t1)
    {
        on[t0 * L + lane] = 0.95f;

        if (t0 > 0) {
            on[(t0 - 1) * L + lane] = 0.4f;
        }

        for (int t = t0; t <= t1; t++) {
            fr[t * L + lane] = 0.9f;
        }

        off[t1 * L + lane] = 0.9f;
    }

    std::vector<dtt::DecodedNote> decode() const
    {
        return dtt::decodeVoice(on.data(), fr.data(), off.data(), T, L, HOP, dtt::DecodeParams {});
    }
};
} // namespace

TEST_CASE("silence decodes to no notes", "[pure][decode]")
{
    CHECK(Maps {}.decode().empty());
}

TEST_CASE("one clean note decodes to one note at its lane's pitch", "[pure][decode]")
{
    Maps m;
    m.note(39, 50, 100); // lane 39 = MIDI 60 (lanes start at A0 = 21)
    const auto notes = m.decode();
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].pitch == 60);
    CHECK(std::abs(notes[0].onset - 50 * HOP) <= HOP);
    CHECK(std::abs(notes[0].offset - 100 * HOP) <= 2 * HOP);
}

TEST_CASE("notes come out sorted by onset, one per peak", "[pure][decode]")
{
    Maps m;
    m.note(48, 120, 150); // MIDI 69
    m.note(39, 20, 60); // MIDI 60
    m.note(43, 20, 80); // MIDI 64, same onset
    const auto notes = m.decode();
    REQUIRE(notes.size() == 3);

    for (size_t i = 1; i < notes.size(); i++) {
        CHECK(notes[i - 1].onset <= notes[i].onset);
    }

    CHECK(notes.back().pitch == 69);
}

TEST_CASE("an onset peak without frame activity is a minimum-length note; one below threshold is nothing",
          "[pure][decode]")
{
    Maps m;
    m.on[30 * L + 10] = 0.95f; // above on_th (0.25), no frame activity: the note ends where the frame map is low
    auto notes = m.decode();
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].pitch == 31);
    CHECK(std::abs(notes[0].offset - notes[0].onset - dtt::DecodeParams {}.min_dur) < 1e-12);

    Maps quiet;
    quiet.on[30 * L + 10] = 0.2f;
    quiet.fr[30 * L + 10] = 0.9f;
    CHECK(quiet.decode().empty());
}

TEST_CASE("the grouper's decode puts notes that are alike in one track", "[pure][decode]")
{
    // one window of four notes: two with one embedding and instrument, two with another
    dtt::GroupPredictions P;
    P.n = 4;
    P.K = 2;
    P.E = 2;
    P.W = 24.0;
    P.probs = {0.9f, 0.1f, 0.8f, 0.2f, 0.1f, 0.9f, 0.2f, 0.8f};
    P.emb = {1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f};
    dtt::GroupWindow window;
    window.sel = {0, 1, 2, 3};
    window.emb = P.emb;
    window.probs = P.probs;
    P.wins.push_back(window);

    const std::vector<double> on = {0.5, 1.0, 1.5, 2.0}, off = {0.9, 1.4, 1.9, 2.4}, pitch = {60, 64, 67, 72};
    const std::vector<double> credit = {1.0, 0.0, 0.0, 1.0};
    dtt::GroupDecodeParams prm;
    prm.min_notes = 1;

    dtt::NoteGroups groups = dtt::groupDecode(P, on, off, pitch, {}, prm, credit);
    std::sort(groups.begin(), groups.end());
    REQUIRE(groups.size() == 2);
    CHECK(groups[0] == std::pair<int, std::vector<int>> {0, {0, 1}});
    CHECK(groups[1] == std::pair<int, std::vector<int>> {1, {2, 3}});

    // with no limit on the distance everything merges, in the window's clustering or in the tracklets', and the
    // decode still ends
    for (const bool in_window: {true, false}) {
        prm.tau = in_window ? std::numeric_limits<double>::infinity() : 0.1;
        prm.tau2 = std::numeric_limits<double>::infinity();
        groups = dtt::groupDecode(P, on, off, pitch, {}, prm, credit);
        REQUIRE(groups.size() == 1);
        CHECK(groups[0].second == std::vector<int> {0, 1, 2, 3});
    }
}
