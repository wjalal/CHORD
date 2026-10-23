import torch
import time

def allocate_gpu_memory(gb_to_allocate):
    # Ensure CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. Please check your GPU drivers.")
        return

    print(f"Current allocated memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"Allocating {gb_to_allocate} GB of VRAM...")

    # Calculate number of elements for float32 (4 bytes per element)
    # 1 GB = 1024 * 1024 * 1024 bytes
    bytes_per_gb = 1024 ** 3
    total_bytes = gb_to_allocate * bytes_per_gb
    num_elements = total_bytes // 4

    try:
        # Create a 1D tensor of zeros directly on the GPU
        # We use a large 1D array to avoid dimension constraints
        dummy_tensor = torch.zeros(num_elements, dtype=torch.float32, device='cuda')
        
        print(f"Successfully allocated {gb_to_allocate} GB.")
        print(f"Actual PyTorch reported allocation: {torch.cuda.memory_allocated() / bytes_per_gb:.2f} GB")
        print("Press Ctrl+C to terminate and free the memory.")
        
        # Keep the script alive so the tensor stays in memory
        while True:
            time.sleep(1)
            
    except RuntimeError as e:
        print(f"\nAllocation failed: {e}")
        print("Your GPU may not have enough free space, or context overhead is pushing it over.")
    except KeyboardInterrupt:
        print("\nScript interrupted. Freeing memory...")

if __name__ == "__main__":
    # Specify target gigabytes
    allocate_gpu_memory(40)
