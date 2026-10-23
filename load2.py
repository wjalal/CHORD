import torch
import time
import sys

def continuous_load_test():
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        return
    
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    
    # 1. Target exactly 80% of total VRAM
    total_mem = torch.cuda.get_device_properties(device).total_memory
    target_vram_bytes = int(total_mem * 0.80)
    target_vram_gb = target_vram_bytes / (1024**3)
    
    print(f"====================================================")
    print(f"Targeting ~80% VRAM: {target_vram_gb:.2f} GB")
    print(f"Starting infinite loop. Press Ctrl+C to terminate.")
    print(f"====================================================\n")
    
    # 2. Mathematically size tensors to cleanly consume the target allocation
    # FP32 uses 4 bytes per element. We split the allocation across 3 large buffers.
    bytes_per_fp32 = 4
    total_elements_needed = target_vram_bytes // bytes_per_fp32
    elements_per_matrix = total_elements_needed // 3
    
    # Shape chosen to optimize Tensor Core alignment (multiples of 8/16)
    dim_m = 60000
    dim_n = 16384
    # Adjust dim_k to match the targeted footprint exactly
    dim_k = elements_per_matrix // dim_m  
    
    print(f"Allocating baseline tensors (Shape: {dim_m}x{dim_k} and {dim_k}x{dim_n})...")
    
    try:
        # Static persistent memory allocation (~80% VRAM pinned)
        A = torch.randn(dim_m, dim_k, dtype=torch.float32, device=device)
        B = torch.randn(dim_k, dim_n, dtype=torch.float32, device=device)
        # Pre-allocate output buffer to avoid dynamic allocation overhead/pauses
        C = torch.empty(dim_m, dim_n, dtype=torch.float32, device=device)
        
        allocated_gb = torch.cuda.memory_allocated(device) / (1024**3)
        print(f"Pinned VRAM Allocation: {allocated_gb:.2f} GB achieved.")
        
    except RuntimeError as e:
        print(f"Allocation failed: {e}")
        print("Kill other processes using the GPU and retry.")
        return

    # 3. Persistent Load Saturation Loop
    print("\nEntering compute loop. Saturating execution queues...")
    iter_count = 0
    start_time = time.time()
    
    try:
        while True:
            # We queue multiple operations sequentially without synchronization.
            # This fills the CUDA stream queue so the GPU never goes idle.
            for _ in range(10):
                torch.matmul(A, B, out=C)
            
            # Synchronize once per batch just to update the host console metrics
            torch.cuda.synchronize()
            iter_count += 10
            
            elapsed = time.time() - start_time
            sys.stdout.write(
                f"\rRunning for {elapsed:.1f}s | Iterations completed: {iter_count:6d}"
            )
            sys.stdout.flush()
            
    except KeyboardInterrupt:
        print("\n\nTest stopped by user.")
        print(f"Total active runtime: {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    # Optimize matrix multiplication precision behaviors on Ampere architecture
    torch.backends.cuda.matmul.allow_tf32 = True
    continuous_load_test()

