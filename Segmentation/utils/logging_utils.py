"""
日志工具函数

提供统一的日志配置和管理功能。
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Union


def setup_logger(name: str = 'segmentation',
                level: Union[str, int] = logging.INFO,
                log_file: Optional[Union[str, Path]] = None,
                format_string: Optional[str] = None) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径，如果为None则只输出到控制台
        format_string: 自定义格式字符串
        
    Returns:
        配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除现有的处理器
    logger.handlers.clear()
    
    # 设置默认格式
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string)
    
    # 添加控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 添加文件处理器（如果指定了文件路径）
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class SegmentationLogger:
    """分割系统专用日志记录器"""
    
    def __init__(self, name: str = 'segmentation', 
                 log_dir: Optional[Union[str, Path]] = None):
        """
        初始化分割日志记录器
        
        Args:
            name: 日志记录器名称
            log_dir: 日志目录，如果为None则不写入文件
        """
        self.name = name
        self.log_dir = Path(log_dir) if log_dir else None
        
        # 设置主日志记录器
        log_file = None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.log_dir / f'{name}.log'
        
        self.logger = setup_logger(name, log_file=log_file)
        
        # 设置子模块日志记录器
        self.preprocessing_logger = self._setup_module_logger('preprocessing')
        self.segmentation_logger = self._setup_module_logger('segmentation')
        self.postprocessing_logger = self._setup_module_logger('postprocessing')
        self.metrics_logger = self._setup_module_logger('metrics')
        self.visualization_logger = self._setup_module_logger('visualization')
    
    def _setup_module_logger(self, module_name: str) -> logging.Logger:
        """设置模块专用日志记录器"""
        logger_name = f'{self.name}.{module_name}'
        
        log_file = None
        if self.log_dir:
            log_file = self.log_dir / f'{module_name}.log'
        
        return setup_logger(logger_name, log_file=log_file)
    
    def log_processing_start(self, channels: list, config_info: str = ""):
        """记录处理开始"""
        self.logger.info(f"开始处理 {len(channels)} 个细胞器通道: {channels}")
        if config_info:
            self.logger.info(f"配置信息: {config_info}")
    
    def log_processing_complete(self, results_summary: dict):
        """记录处理完成"""
        self.logger.info("处理完成")
        for channel, summary in results_summary.items():
            self.logger.info(f"{channel}: {summary}")
    
    def log_error(self, error: Exception, context: str = ""):
        """记录错误"""
        error_msg = f"错误: {str(error)}"
        if context:
            error_msg = f"{context} - {error_msg}"
        self.logger.error(error_msg, exc_info=True)
    
    def log_warning(self, message: str, context: str = ""):
        """记录警告"""
        warning_msg = message
        if context:
            warning_msg = f"{context} - {warning_msg}"
        self.logger.warning(warning_msg)
    
    def log_performance(self, operation: str, duration: float, 
                       additional_info: dict = None):
        """记录性能信息"""
        perf_msg = f"性能: {operation} 耗时 {duration:.2f} 秒"
        if additional_info:
            perf_msg += f", 额外信息: {additional_info}"
        self.logger.info(perf_msg)


# 全局日志记录器实例
_global_logger = None


def get_logger() -> SegmentationLogger:
    """获取全局日志记录器实例"""
    global _global_logger
    if _global_logger is None:
        _global_logger = SegmentationLogger()
    return _global_logger


def set_global_logger(logger: SegmentationLogger):
    """设置全局日志记录器实例"""
    global _global_logger
    _global_logger = logger