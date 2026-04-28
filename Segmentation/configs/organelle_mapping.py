"""
细胞器类型映射

定义细胞器通道名称到分割策略类型的映射关系。
"""

# 细胞器类型映射字典
ORGANELLE_TYPE_MAPPING = {
    # 离散型细胞器 - 点状/颗粒状/小团块形态
    'lysosome': 'discrete',
    'peroxisome': 'discrete', 
    'lipid_droplet': 'discrete',
    'nucleus_discrete': 'discrete',
    
    # 连绵型细胞器 - 网状/丝状/层叠形态
    'endoplasmic_reticulum': 'continuous',
    'cytoskeleton': 'continuous',
    'golgi_continuous': 'continuous',
    
    # 团块型细胞器 - 局部集中块状形态
    'golgi_clustered': 'clustered',
    'nucleus_clustered': 'clustered',
    
    # 可变型细胞器 - 形态可变
    'mitochondria': 'variable'
}

# 反向映射：从策略类型到细胞器列表
STRATEGY_TO_ORGANELLES = {
    'discrete': ['lysosome', 'peroxisome', 'lipid_droplet', 'nucleus_discrete'],
    'continuous': ['endoplasmic_reticulum', 'cytoskeleton', 'golgi_continuous'],
    'clustered': ['golgi_clustered', 'nucleus_clustered'],
    'variable': ['mitochondria']
}

# 细胞器显示名称映射
ORGANELLE_DISPLAY_NAMES = {
    'lysosome': '溶酶体',
    'peroxisome': '过氧化物酶体',
    'lipid_droplet': '脂滴',
    'nucleus_discrete': '细胞核(离散)',
    'endoplasmic_reticulum': '内质网',
    'cytoskeleton': '细胞骨架',
    'golgi_continuous': '高尔基体(连绵)',
    'golgi_clustered': '高尔基体(团块)',
    'nucleus_clustered': '细胞核(团块)',
    'mitochondria': '线粒体'
}

# 细胞器形态特征描述
ORGANELLE_MORPHOLOGY_DESCRIPTIONS = {
    'discrete': '呈点状、颗粒状或小团块形态，适合使用Cellpose或LoG检测',
    'continuous': '呈网状、丝状或层叠形态，适合使用U-Net语义分割和骨架化',
    'clustered': '呈局部集中的块状形态，优先使用阈值分割，必要时使用U-Net',
    'variable': '形态可在碎片化和网络化之间变化，需要自适应策略选择'
}


def get_organelle_type(organelle_name: str) -> str:
    """
    根据细胞器名称获取分割策略类型
    
    Args:
        organelle_name: 细胞器名称
        
    Returns:
        分割策略类型
        
    Raises:
        ValueError: 如果细胞器名称未知
    """
    if organelle_name not in ORGANELLE_TYPE_MAPPING:
        raise ValueError(f"Unknown organelle: {organelle_name}")
    
    return ORGANELLE_TYPE_MAPPING[organelle_name]


def get_organelles_by_type(strategy_type: str) -> list:
    """
    根据策略类型获取细胞器列表
    
    Args:
        strategy_type: 策略类型
        
    Returns:
        细胞器名称列表
        
    Raises:
        ValueError: 如果策略类型未知
    """
    if strategy_type not in STRATEGY_TO_ORGANELLES:
        raise ValueError(f"Unknown strategy type: {strategy_type}")
    
    return STRATEGY_TO_ORGANELLES[strategy_type]


def get_display_name(organelle_name: str) -> str:
    """
    获取细胞器的显示名称
    
    Args:
        organelle_name: 细胞器名称
        
    Returns:
        显示名称
    """
    return ORGANELLE_DISPLAY_NAMES.get(organelle_name, organelle_name)


def get_morphology_description(strategy_type: str) -> str:
    """
    获取形态特征描述
    
    Args:
        strategy_type: 策略类型
        
    Returns:
        形态特征描述
    """
    return ORGANELLE_MORPHOLOGY_DESCRIPTIONS.get(strategy_type, "未知形态类型")