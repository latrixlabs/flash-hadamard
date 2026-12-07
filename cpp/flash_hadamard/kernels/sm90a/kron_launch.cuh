#pragma once
#include "flash_hadamard/api.h"

namespace fhad::sm90a {
// Returns cudaErrorNotSupported for layouts handled by the generic path.
cudaError_t try_kron_tile(const HadamardKronDesc&,cudaStream_t);
}
