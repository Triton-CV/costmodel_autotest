from triton_ascend_kernels.attention.dsa_lightning_indexer import dsa_lightning_indexer_forward

import os
import re
import time
import torch
import pytest
import torch_npu

import numpy as np

def forward_torch(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
):
    b, m, h, d = q.shape
    n = k_cache.shape[1]
    index_score = torch.zeros((b, m, n), dtype=torch.float32, device=q.device)

    for batch_id in range(b):
        for m_id in range(m):
            q_slice = q[batch_id, m_id].to(torch.float32)
            k_slice = k_cache[batch_id].to(torch.float32)
            relu_out = torch.maximum(
                torch.matmul(
                    q_slice.to(torch.float32), k_slice.to(torch.float32).transpose(0, 1)
                ),
                torch.tensor(0),
            )
            weight_out = relu_out * weights[batch_id, m_id].unsqueeze(-1)
            reduce_out = torch.sum(weight_out, dim=0)
            index_score[batch_id, m_id] = reduce_out
    return index_score

def pytest_nodeid_to_safe_name(nodeid: str) -> str:
    """把pytest nodeid转为linux安全文件名"""
    nodeid0 = nodeid.replace(" (call)", "")
    safe = re.sub(r"[.:(), \[\]\/\\]", "_", nodeid0)
    # 把连续下划线合并成一个，避免出现多个___
    safe = re.sub(r"_+", "_", safe)
    safe = safe.rstrip("_")
    print(f"pytest_nodeid_to_safe_name {nodeid} to {safe}")
    return safe



# @pytest.mark.parametrize(
#     "batch, q_seq, k_seq, q_headnum, dim, dtype",
#     [
#         (
#             batch,
#             q_seq,
#             k_seq,
#             64,
#             128,
#             dtype,
#         )
#         for batch in [1, 2, 4, 5]
#         for q_seq, k_seq in [[1, 1024], [1024, 1024], [1, 4096], [4096, 4096]]
#         for dtype in [torch.bfloat16, torch.float16]
#     ],
# )

# @pytest.mark.parametrize(
#     "batch, q_seq, k_seq, q_headnum, dim, dtype",
#     [
#         (
#             batch,
#             q_seq,
#             k_seq,
#             64,
#             128,
#             dtype,
#         )
#         for batch in [1]
#         for q_seq, k_seq in [[1, 1024]]
#         for dtype in [torch.float16]
#     ],
# )

@pytest.mark.parametrize(
    "batch, q_seq, k_seq, q_headnum, dim, dtype",
    [
        (
            batch,
            q_seq,
            k_seq,
            64,
            128,
            dtype,
        )
        for batch in [1, 2, 4, 5]
        for q_seq, k_seq in [[1, 1024], [1024, 1024], [1, 4096], [4096, 4096]]
        for dtype in [torch.bfloat16, torch.float16]
    ],
)
def test_dsa_lightning_indexer(batch, q_seq, k_seq, q_headnum, dim, dtype):
    device = "npu"
    query = torch.tensor(
        np.random.uniform(-10, 10, (batch, q_seq, q_headnum, dim)),
        device=device,
        dtype=dtype,
    )
    weights = torch.tensor(
        np.random.uniform(-1, 1, (batch, q_seq, q_headnum)),
        device=device,
        dtype=torch.float32,
    )
    k_cache = torch.tensor(
        np.random.uniform(-10, 10, (batch, k_seq, dim)),
        device=device,
        dtype=dtype,
    )

    active = 5
    profiling_dir="./npu_profiling"
    if not os.path.exists(profiling_dir):
            os.makedirs(profiling_dir)
            
            
    caseid_o = os.environ.get("PYTEST_CURRENT_TEST", "")
    caseid = pytest_nodeid_to_safe_name(caseid_o)

    current_time = time.time()
    local_time = time.localtime(current_time)
    date_str = time.strftime("%Y%m%d%H%M%S", local_time)

    profiling_dir = os.path.join(profiling_dir, f"{caseid}_{date_str}")            
            
            
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
        l2_cache=False,
        data_simplification=False,
    )            

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=5, active=active, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(profiling_dir),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    ) as prof:
        for _ in range(10):
            triton_out = dsa_lightning_indexer_forward(query, weights, k_cache)
            torch.npu.synchronize()
            prof.step()

    # pytorch_out = forward_torch(query, weights, k_cache)

    # torch.testing.assert_close(triton_out, pytorch_out, atol=0.01, rtol=0.01)
    return