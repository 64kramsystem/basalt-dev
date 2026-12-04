// src/models/qwen4exp/load/peers.cpp - see peers.hpp.
#include "peers.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::models::qwen4exp::engine_local {

void TierPeers::set_open(const Open& in) {
    in_ = in;
    simulated_used_.assign(in.simulated ? in.simulated->cards.size() : 0, 0);
    outside_.clear();
    for (const auto& pr : *in.profile)
        if (in.main->slot_of(pr.first, pr.second) < 0) outside_.push_back(pr);
}

bool TierPeers::peer_card(size_t card, int device, std::string& err) {
    while (more_.size() + 2 <= card) more_.push_back(std::make_unique<basalt::core::PeerExperts>());
    auto& p = tier(card);
    const bool sim = in_.simulated != nullptr;
    const uint64_t before = sim ? basalt::core::card_free_bytes(device) : 0;
    if (!p.prepare(device, *in_.src, in_.n_layers, in_.n_expert, in_.n_embd, in_.n_ff, err, sim)) return false;
    if (sim) {
        if (!p.simulate_link(basalt::kernels::cpu::expert_layout().max_blob, err)) return false;
        simulated_used_[card] = before - std::min(before, p.room());
    }
    return true;
}

uint64_t TierPeers::peer_room(size_t card) const {
    uint64_t free = tier(card).room();
    if (in_.simulated) {
        const uint64_t budget = in_.simulated->cards[card].free;
        free = std::min(free, budget - std::min(budget, simulated_used_[card]));
    }
    const uint64_t keep = in_.keep ? in_.keep(card) : 0;
    return free > keep ? free - keep : 0;
}

basalt::model::PeerSpec TierPeers::peer_spec() const {
    basalt::model::PeerSpec s;
    s.deal = basalt::model::PeerDeal::Experts;
    for (const auto& pr : outside_) s.unit.push_back(basalt::core::PeerExperts::slot_bytes(pr.first));
    s.reserve = in_.reserve;
    if (in_.stages) {
        s.stage_layers = (int) in_.n_layers;
        s.stage_lo = 2;   // the first two layers stay on the main card
    }
    return s;
}

bool TierPeers::peer_place(const basalt::model::PeerPlacement& p, std::string& err) {
    int64_t held = in_.main->slots();
    const size_t n = p.held.size();
    for (size_t card = 1; card < n; ++card) {
        std::vector<std::pair<int32_t, int32_t>> pick;
        for (size_t j = 0; j < outside_.size() && j < p.owner.size(); ++j)
            if (p.owner[j] == (int) card) pick.push_back(outside_[j]);
        basalt::core::PeerExperts& t = tier(card);
        if (!t.fill(pick, *in_.reads, err)) return false;
        in_.after->push_back([&t](std::string& e) { return t.verify_fill(e); });
        held += t.resident();
        basalt::log::info("basalt generate", "peer GPU %d: %lld experts, %.2f GiB (read in the start's pass)", t.device(),
                          (long long) t.resident(), t.gib());
    }
    basalt::log::info("basalt generate", "with the main card's %lld experts that is %lld of %lld on the GPUs",
                      (long long) in_.main->slots(), (long long) held, (long long) (in_.n_layers * in_.n_expert));
    return true;
}

std::string TierPeers::peer_main() const {
    char b[96];
    std::snprintf(b, sizeof b, "dense, KV, %lld experts (%.1f GiB)", (long long) in_.main->slots(), in_.main->gib());
    return b;
}

}  // namespace basalt::models::qwen4exp::engine_local
