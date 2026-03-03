import torch
import psutil
import os
from typing import Optional

def monitor_gpu_memory(
    device_id: int = 0,
    print_detail: bool = True
) -> Optional[dict]:
    """
    监控GPU显存使用情况（仅CUDA生效）
    :param device_id: GPU编号
    :param print_detail: 是否打印详细信息
    :return: 显存信息字典（已用/总/剩余，单位MB），CPU返回None
    """
    if not torch.cuda.is_available():
        if print_detail:
            print("⚠️ 未检测到CUDA，跳过GPU显存监控")
        return None
    
    # 获取GPU信息
    gpu_id = f"cuda:{device_id}"
    device = torch.device(gpu_id)
    
    # 显存统计（字节转MB）
    total_mem = torch.cuda.get_device_properties(device).total_memory / 1024 / 1024
    used_mem = torch.cuda.memory_allocated(device) / 1024 / 1024
    free_mem = total_mem - used_mem
    max_allocated = torch.cuda.max_memory_allocated(device) / 1024 / 1024
    
    # 打印详细信息
    if print_detail:
        print(f"\n📊 GPU {device_id} 显存监控：")
        print(f"   总显存：{total_mem:.1f} MB")
        print(f"   已用显存：{used_mem:.1f} MB")
        print(f"   剩余显存：{free_mem:.1f} MB")
        print(f"   峰值显存：{max_allocated:.1f} MB")
        
        # 显存阈值警告（剩余<200MB）
        if free_mem < 200:
            print("⚠️ 剩余显存不足200MB，建议降低批次大小或使用FP16！")
    
    return {
        "total": total_mem,
        "used": used_mem,
        "free": free_mem,
        "max_allocated": max_allocated
    }

def clear_gpu_cache(device_id: int = 0):
    """
    清理GPU缓存（释放未使用的显存）
    :param device_id: GPU编号
    """
    if not torch.cuda.is_available():
        print("⚠️ 未检测到CUDA，跳过缓存清理")
        return
    
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated(device_id)
    print(f"✅ GPU {device_id} 缓存已清理")

def monitor_cpu_memory(print_detail: bool = True) -> dict:
    """
    监控CPU内存使用情况
    :param print_detail: 是否打印详细信息
    :return: 内存信息字典（已用/总/剩余，单位GB）
    """
    # 获取内存信息
    mem = psutil.virtual_memory()
    total_mem = mem.total / 1024 / 1024 / 1024
    used_mem = mem.used / 1024 / 1024 / 1024
    free_mem = mem.available / 1024 / 1024 / 1024
    mem_percent = mem.percent
    
    if print_detail:
        print(f"\n💻 CPU 内存监控：")
        print(f"   总内存：{total_mem:.1f} GB")
        print(f"   已用内存：{used_mem:.1f} GB")
        print(f"   剩余内存：{free_mem:.1f} GB")
        print(f"   内存使用率：{mem_percent:.1f}%")
        
        # 内存阈值警告（使用率>90%）
        if mem_percent > 90:
            print("⚠️ CPU内存使用率超过90%，建议关闭其他程序！")
    
    return {
        "total": total_mem,
        "used": used_mem,
        "free": free_mem,
        "percent": mem_percent
    }

# 测试用例
if __name__ == "__main__":
    monitor_cpu_memory()
    monitor_gpu_memory()
    clear_gpu_cache()