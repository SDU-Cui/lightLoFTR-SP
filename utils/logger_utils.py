import logging
import os
import time
from typing import Optional

def init_logger(
    logger_name: str = "LightLoFTR-SP",
    log_dir: str = "./logs",
    level: int = logging.INFO,
    save_to_file: bool = True,
    console_output: bool = True
) -> logging.Logger:
    """
    初始化日志器：同时输出到控制台和文件，按日期分文件
    :param logger_name: 日志器名称
    :param log_dir: 日志保存目录
    :param level: 日志级别（INFO/DEBUG/ERROR）
    :param save_to_file: 是否保存到文件
    :param console_output: 是否输出到控制台
    :return: 配置好的日志器
    """
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    
    # 初始化日志器
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.handlers.clear()  # 清除重复处理器
    
    # 日志格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # 控制台输出
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件输出（按日期命名）
    if save_to_file:
        date_str = time.strftime("%Y%m%d", time.localtime())
        log_file = os.path.join(log_dir, f"{logger_name}_{date_str}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    logger.info(f"✅ 日志器初始化完成 | 日志目录：{log_dir}")
    return logger

# 测试用例
if __name__ == "__main__":
    logger = init_logger()
    logger.info("测试INFO级别日志")
    logger.debug("测试DEBUG级别日志")
    logger.error("测试ERROR级别日志")