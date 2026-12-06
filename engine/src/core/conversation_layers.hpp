#pragma once

// The session's carve (#216), shared by the conversation state and snapshot sources: `qsa_states` keeps global
// ordinals and holds the owned ones [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows.  A
// whole-model session owns every layer.

#include "strata/core/session.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core::conversation_detail {

inline size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
inline const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

}  // namespace strata::core::conversation_detail
