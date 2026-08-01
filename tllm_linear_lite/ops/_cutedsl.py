# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Shared optional CuTe DSL dependency probe for low-level operators.

Requires optional dependencies:
    pip install "nvidia-cutlass-dsl[cu13]>=4.6.1" cuda-core apache-tvm-ffi==0.1.12

Usage:
    from tllm_linear_lite.ops._cutedsl import IS_CUTLASS_DSL_AVAILABLE
"""

import logging
import platform

logger = logging.getLogger(__name__)

IS_CUTLASS_DSL_AVAILABLE = False

if platform.system() == "Windows":
    logger.debug("cutlass DSL is not supported on Windows")
else:
    try:
        import cutlass
        import cutlass.cute  # noqa: F401

        IS_CUTLASS_DSL_AVAILABLE = True
        logger.info("cutlass DSL is available (nvidia-cutlass-dsl found)")
    except ImportError as error:
        logger.debug(
            "cutlass DSL is not available: %s. Install with: pip install "
            "'nvidia-cutlass-dsl[cu13]>=4.6.1' cuda-core "
            "apache-tvm-ffi==0.1.12",
            error,
        )
