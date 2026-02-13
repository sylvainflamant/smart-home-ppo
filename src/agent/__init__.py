try:
    from .ppo_agent import PPOWaterHeaterAgent, WaterHeaterPolicy, WaterHeaterFeatureExtractor
    from .smart_home_ppo_agent import SmartHomePPOAgent, SmartHomeFeatureExtractor, SmartHomePolicy
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .numpy_ppo_agent import NumpyPPOAgent

if TORCH_AVAILABLE:
    __all__ = ['PPOWaterHeaterAgent', 'WaterHeaterPolicy', 'WaterHeaterFeatureExtractor', 
               'SmartHomePPOAgent', 'SmartHomeFeatureExtractor', 'SmartHomePolicy', 'NumpyPPOAgent']
else:
    __all__ = ['NumpyPPOAgent']