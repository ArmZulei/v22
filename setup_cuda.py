#!/usr/bin/env python3
"""
Script para configurar ambiente CUDA obrigatório
Execute ANTES de treinar: python setup_cuda.py
"""

import os
import yaml
from pathlib import Path
import torch

def setup_cuda_environment():
    """Configura ambiente para forçar uso de CUDA"""
    
    print("=" * 60)
    print("CONFIGURANDO AMBIENTE CUDA")
    print("=" * 60)
    
    # 1. Verificar CUDA
    if not torch.cuda.is_available():
        print("❌ ERRO: CUDA não disponível!")
        print("\nVerifique:")
        print("1. GPU NVIDIA instalada")
        print("2. Drivers NVIDIA atualizados")
        print("3. PyTorch com CUDA:")
        print("   pip uninstall torch torchvision torchaudio -y")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False
    
    print(f"✓ CUDA disponível: {torch.version.cuda}")
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ Memória: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    
    # 2. Configurar variáveis de ambiente
    env_vars = {
        "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_LAUNCH_BLOCKING": "1",
        "ACCELERATE_USE_CPU": "False",
        "FORCE_CUDA": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"
    }
    
    print("\n" + "=" * 60)
    print("CONFIGURANDO VARIÁVEIS DE AMBIENTE")
    print("=" * 60)
    
    for key, value in env_vars.items():
        os.environ[key] = value
        print(f"✓ {key}={value}")
    
    # 3. Criar configuração do Accelerate
    accelerate_config = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "NO",
        "downcast_bf16": "no",
        "machine_rank": 0,
        "main_training_function": "main",
        "mixed_precision": "fp16",
        "num_machines": 1,
        "num_processes": 1,
        "rdzv_backend": "static",
        "same_network": True,
        "tpu_env": [],
        "tpu_use_cluster": False,
        "tpu_use_sudo": False,
        "use_cpu": False
    }
    
    cache_dir = Path.home() / ".cache" / "huggingface" / "accelerate"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    config_file = cache_dir / "default_config.yaml"
    
    print("\n" + "=" * 60)
    print("CONFIGURANDO ACCELERATE")
    print("=" * 60)
    
    with open(config_file, 'w') as f:
        yaml.dump(accelerate_config, f)
    
    print(f"✓ Configuração salva em: {config_file}")
    print("✓ use_cpu: False")
    print("✓ mixed_precision: fp16")
    
    # 4. Testar alocação na GPU
    print("\n" + "=" * 60)
    print("TESTANDO ALOCAÇÃO GPU")
    print("=" * 60)
    
    try:
        # Criar tensor de teste na GPU
        test_tensor = torch.randn(1000, 1000).cuda()
        print(f"✓ Tensor alocado na GPU: {test_tensor.device}")
        
        # Teste de operação
        result = test_tensor @ test_tensor.T
        print(f"✓ Operação matricial executada na GPU")
        
        # Limpar
        del test_tensor, result
        torch.cuda.empty_cache()
        print(f"✓ Memória GPU liberada")
        
    except Exception as e:
        print(f"❌ Erro no teste GPU: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✅ CONFIGURAÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 60)
    print("\nAgora você pode executar:")
    print("  python train.py")
    print("\nO treinamento usará APENAS a GPU.")
    
    return True


if __name__ == "__main__":
    success = setup_cuda_environment()
    exit(0 if success else 1)
