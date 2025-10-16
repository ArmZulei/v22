#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de Treinamento OTIMIZADO - COM DETECÇÃO AUTOMÁTICA DE CAMPOS
Versão melhorada que detecta automaticamente a estrutura do JSON
*** VERSÃO CUDA OBRIGATÓRIO ***
"""

import os
import json
import logging
import subprocess
import shutil
import gc
from pathlib import Path
from typing import Dict, List
from datetime import datetime
import zipfile

# FORÇAR CUDA ANTES DE QUALQUER IMPORTAÇÃO
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["ACCELERATE_USE_CPU"] = "False"
os.environ["FORCE_CUDA"] = "1"

# Importações condicionais para evitar erros
try:
    import yaml
except ImportError:
    yaml = None

try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
        TrainerCallback
    )
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Registrar modelo USBABC
try:
    from modeling_usbabc import USBABCConfig, USBABCForCausalLM
    from transformers import AutoConfig, AutoModelForCausalLM
    
    # Registrar no sistema transformers
    AutoConfig.register("usbabc", USBABCConfig)
    AutoModelForCausalLM.register(USBABCConfig, USBABCForCausalLM)
    print("✓ Modelo USBABC registrado no sistema de treinamento")
except ImportError as e:
    print(f"⚠️ Aviso: Modelo USBABC não disponível: {e}")

# Importações para suporte universal
try:
    from safetensors import safe_open
    from safetensors.torch import save_file as save_safetensors
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

try:
    import gguf
    HAS_GGUF = True
except ImportError:
    HAS_GGUF = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AITrainingSystem:
    """Sistema otimizado com detecção automática de estrutura JSON - CUDA OBRIGATÓRIO"""
    
    def __init__(self, config_path: str = "config/training_config.yaml"):
        # VERIFICAÇÃO CRÍTICA: CUDA DEVE ESTAR DISPONÍVEL
        if not torch.cuda.is_available():
            raise RuntimeError(
                "❌ CUDA NÃO DISPONÍVEL!\n"
                "Este sistema requer GPU NVIDIA com CUDA instalado.\n"
                "Verifique:\n"
                "1. Se você tem uma GPU NVIDIA instalada\n"
                "2. Se os drivers NVIDIA estão instalados\n"
                "3. Se PyTorch foi instalado com suporte CUDA\n"
                "   Comando: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
            )
        
        # CONFIGURAR ACCELERATE PARA USAR APENAS GPU
        os.environ["ACCELERATE_USE_CPU"] = "False"
        os.environ["ACCELERATE_MIXED_PRECISION"] = "fp16"
        
        # Criar arquivo de configuração do Accelerate
        self._create_accelerate_config()
        
        logger.info("=" * 60)
        logger.info("🚀 CUDA VERIFICADO E ATIVO")
        logger.info(f"📊 GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"💾 Memória GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        logger.info(f"🔢 CUDA Version: {torch.version.cuda}")
        logger.info("=" * 60)
        
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.dataset = None
        self.original_gguf_path = None
        self.temp_hf_dir = "temp_modelo_hf"
        self.adapter_dir = "temp_lora_adapter"
        
        Path("modelos").mkdir(exist_ok=True)
        Path("dados").mkdir(exist_ok=True)
        Path(self.adapter_dir).mkdir(exist_ok=True)
        
        # Configurar PyTorch para usar CUDA de forma agressiva
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        logger.info("✓ Sistema inicializado (modo CUDA otimizado)")
    
    def _create_accelerate_config(self):
        """Cria configuração do Accelerate para forçar GPU"""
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
        
        # Criar diretório de cache do Accelerate
        cache_dir = Path.home() / ".cache" / "huggingface" / "accelerate"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Salvar configuração
        config_file = cache_dir / "default_config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(accelerate_config, f)
        
        logger.info(f"✓ Configuração Accelerate criada em: {config_file}")
    
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações otimizadas"""
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Usando config padrão otimizado: {e}")
        
        return {
            'training': {
                'batch_size': 2,  # Aumentado para melhor uso da GPU
                'epochs': 1,
                'learning_rate': 2e-4,
                'max_length': 512,  # Aumentado para melhor uso da GPU
                'gradient_accumulation_steps': 4,
                'logging_steps': 5,
                'save_steps': 99999,
                'warmup_steps': 5,
                'output_model_path': 'modelos/modelo_treinado.gguf'
            },
            'lora': {
                'r': 8,
                'lora_alpha': 16,
                'lora_dropout': 0.05,
                'target_modules': ["q_proj", "v_proj"]
            }
        }
    
    def _detect_model_format(self, model_path: str) -> str:
        """Detecta formato do modelo"""
        path = Path(model_path)
        suffix = path.suffix.lower()
        
        if suffix == '.zip':
            return 'zip'
        elif suffix == '.gguf':
            return 'gguf'
        elif suffix == '.safetensors':
            return 'safetensors'
        elif suffix in ['.bin', '.pt', '.pth']:
            return 'pytorch'
        elif path.is_dir():
            if (path / 'config.json').exists():
                return 'huggingface'
        
        return 'unknown'
    
    def _is_usbabc_model(self, model_path: str) -> bool:
        """Verifica se é um modelo USBABC analisando arquivos"""
        try:
            if os.path.isdir(model_path):
                config_path = os.path.join(model_path, 'config.json')
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                        arch = config.get('architectures', [])
                        return any('usbabc' in str(a).lower() for a in arch)
            
            elif model_path.endswith(('.safetensors', '.bin', '.pt', '.pth')):
                if model_path.endswith('.safetensors') and HAS_SAFETENSORS:
                    from safetensors import safe_open
                    with safe_open(model_path, framework="pt", device="cuda") as f:
                        keys = list(f.keys())
                        return any('usbabc' in key.lower() for key in keys[:10])
                
                elif model_path.endswith(('.bin', '.pt', '.pth')):
                    checkpoint = torch.load(model_path, map_location='cuda', weights_only=False)
                    if isinstance(checkpoint, dict):
                        state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
                        if isinstance(state_dict, dict):
                            keys = list(state_dict.keys())
                            return any('usbabc' in key.lower() for key in keys[:10])
            
            return False
        except Exception as e:
            logger.warning(f"Erro ao verificar modelo USBABC: {e}")
            return False
    
    def _detect_model_type(self, model_path: str) -> str:
        """Detecta tipo do modelo pelo nome ou metadados"""
        name = os.path.basename(model_path).lower()
        
        if 'usbabc' in name or self._is_usbabc_model(model_path):
            logger.info("🎯 Modelo USBABC detectado!")
            return "USBABC_CUSTOM"
        
        try:
            format_type = self._detect_model_format(model_path)
            
            if format_type == 'gguf' and HAS_GGUF:
                reader = gguf.GGUFReader(model_path)
                for key, value in reader.fields.items():
                    if 'name' in key.lower():
                        model_name = str(value).lower()
                        if 'usbabc' in model_name:
                            return "USBABC_CUSTOM"
                        elif 'qwen' in model_name:
                            return "Qwen/Qwen2.5-1.5B-Instruct"
                        elif 'llama' in model_name:
                            return "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                        elif 'mistral' in model_name:
                            return "mistralai/Mistral-7B-Instruct-v0.3"
            
            elif format_type == 'huggingface':
                config_path = Path(model_path) / 'config.json'
                if config_path.exists():
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                        arch = config.get('architectures', [''])[0].lower()
                        if 'usbabc' in arch:
                            return "USBABC_CUSTOM"
                        elif 'qwen' in arch:
                            return "Qwen/Qwen2.5-1.5B-Instruct"
                        elif 'llama' in arch:
                            return "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                        elif 'mistral' in arch:
                            return "mistralai/Mistral-7B-Instruct-v0.3"
        
        except Exception as e:
            logger.warning(f"Erro ao detectar metadados: {e}")
        
        if "usbabc" in name:
            return "USBABC_CUSTOM"
        elif "qwen" in name:
            return "Qwen/Qwen2.5-1.5B-Instruct"
        elif "llama-3" in name or "llama3" in name:
            return "meta-llama/Llama-3.2-1B-Instruct"
        elif "llama" in name:
            return "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        elif "mistral" in name:
            return "mistralai/Mistral-7B-Instruct-v0.3"
        elif "phi" in name:
            return "microsoft/phi-2"
        else:
            return "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    def _convert_gguf_to_hf(self, gguf_path: str) -> str:
        """Converte GGUF para HF - CUDA FORÇADO"""
        logger.info("=" * 60)
        logger.info("PREPARANDO MODELO PARA TREINAMENTO (GPU)")
        logger.info("=" * 60)
        
        self.original_gguf_path = os.path.abspath(gguf_path)
        base_model = self._detect_model_type(gguf_path)
        
        logger.info(f"🔍 Detectado: {base_model}")
        logger.info(f"📦 GGUF original: {gguf_path}")
        
        if base_model == "USBABC_CUSTOM":
            logger.info("🎯 Modelo USBABC GGUF detectado! Carregando diretamente...")
            self._load_usbabc_model(gguf_path)
            return base_model
        
        fallback_models = [
            base_model,
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "distilgpt2"
        ]
        
        for attempt, model_name in enumerate(fallback_models):
            try:
                logger.info(f"📥 Tentativa {attempt + 1}: {model_name}")
                
                cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
                if self._verify_cached_model(model_name, cache_dir):
                    logger.info(f"✅ Usando modelo em cache: {model_name}")
                else:
                    logger.info(f"📥 Baixando modelo: {model_name}")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    use_fast=False,
                    resume_download=True
                )
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                # FORÇAR CUDA - SEM FALLBACK PARA CPU
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="cuda",
                    trust_remote_code=True,
                    low_cpu_mem_usage=False,
                    resume_download=True
                )
                
                # Garantir que o modelo está na GPU
                self.model = self.model.cuda()
                
                logger.info(f"✅ Modelo carregado na GPU: {model_name}")
                logger.info(f"🎮 Dispositivo: {next(self.model.parameters()).device}")
                return model_name
                
            except Exception as e:
                logger.warning(f"⚠️ Falha na tentativa {attempt + 1}: {e}")
                if "invalid JSON in header" in str(e) or "EOF while parsing" in str(e):
                    logger.warning("🔄 Arquivo corrompido detectado, tentando próximo modelo...")
                    self._clear_corrupted_cache(model_name)
                continue
        
        raise Exception("❌ Todos os modelos fallback falharam. Verifique sua conexão com a internet.")
    
    def _verify_cached_model(self, model_name: str, cache_dir: str) -> bool:
        """Verifica se o modelo em cache está íntegro"""
        try:
            import glob
            model_cache_pattern = os.path.join(cache_dir, f"models--{model_name.replace('/', '--')}")
            cache_dirs = glob.glob(model_cache_pattern + "*")
            
            if not cache_dirs:
                return False
            
            for cache_path in cache_dirs:
                safetensors_files = glob.glob(os.path.join(cache_path, "**", "*.safetensors"), recursive=True)
                for st_file in safetensors_files:
                    try:
                        from safetensors import safe_open
                        with safe_open(st_file, framework="pt") as f:
                            if len(f.keys()) == 0:
                                return False
                    except Exception:
                        return False
            
            return True
        except Exception:
            return False
    
    def _clear_corrupted_cache(self, model_name: str):
        """Remove cache corrompido do modelo"""
        try:
            import shutil
            import glob
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            model_cache_pattern = os.path.join(cache_dir, f"models--{model_name.replace('/', '--')}")
            cache_dirs = glob.glob(model_cache_pattern + "*")
            
            for cache_path in cache_dirs:
                if os.path.exists(cache_path):
                    shutil.rmtree(cache_path)
                    logger.info(f"🗑️ Cache corrompido removido: {cache_path}")
        except Exception as e:
            logger.warning(f"⚠️ Não foi possível limpar cache: {e}")
    
    def load_model(self, model_path: str = None):
        """Carrega modelo universal com LoRA - CUDA FORÇADO"""
        try:
            if not model_path:
                raise ValueError("Caminho do modelo é obrigatório")
            
            format_type = self._detect_model_format(model_path)
            logger.info(f"📦 Formato detectado: {format_type}")
            
            if format_type == 'zip':
                logger.info(f"📦 ZIP detectado: {model_path}")
                self._load_zip_model(model_path)
                
            elif format_type == 'gguf':
                logger.info(f"⚙️ GGUF detectado: {model_path}")
                self._convert_gguf_to_hf(model_path)
                
            elif format_type == 'safetensors':
                logger.info(f"🔒 SafeTensors detectado: {model_path}")
                self._load_safetensors_model(model_path)
                
            elif format_type == 'pytorch':
                logger.info(f"🔥 PyTorch detectado: {model_path}")
                self._load_pytorch_model(model_path)
                
            elif format_type == 'huggingface':
                logger.info(f"🤗 HuggingFace detectado: {model_path}")
                self._load_huggingface_model(model_path)
                
            else:
                logger.warning(f"⚠️ Formato desconhecido, tentando como HuggingFace: {model_path}")
                self._load_huggingface_model(model_path)
            
            # Garantir que o modelo está na GPU
            if self.model is not None:
                self.model = self.model.cuda()
                logger.info(f"🎮 Modelo movido para GPU: {next(self.model.parameters()).device}")
            
            target_modules = self._get_target_modules()
            
            lora_cfg = self.config.get('lora', {})
            lora_config = LoraConfig(
                r=lora_cfg.get('r', 8),
                lora_alpha=lora_cfg.get('lora_alpha', 16),
                target_modules=target_modules,
                lora_dropout=lora_cfg.get('lora_dropout', 0.05),
                bias="none",
                task_type=TaskType.CAUSAL_LM
            )
            
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
            
            # Garantir que LoRA está na GPU
            self.model = self.model.cuda()
            
            logger.info("✓ Modelo pronto (LoRA aplicado na GPU)")
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar: {e}")
            raise
    
    def _get_target_modules(self):
        """Detecta automaticamente os módulos alvo para LoRA"""
        try:
            module_patterns = {
                'gpt2': ['c_attn', 'c_proj'],
                'llama': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
                'mistral': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
                'qwen': ['c_attn', 'c_proj'],
                'phi': ['q_proj', 'v_proj', 'k_proj', 'o_proj'],
                'gemma': ['q_proj', 'v_proj', 'k_proj', 'o_proj']
            }
            
            all_modules = []
            for name, module in self.model.named_modules():
                if hasattr(module, 'weight') and len(module.weight.shape) == 2:
                    all_modules.append(name.split('.')[-1])
            
            for arch, patterns in module_patterns.items():
                found_modules = [m for m in patterns if m in all_modules]
                if found_modules:
                    logger.info(f"🎯 Detectada arquitetura {arch}, usando módulos: {found_modules}")
                    return found_modules
            
            common_patterns = ['attn', 'attention', 'proj', 'linear', 'dense']
            fallback_modules = []
            
            for pattern in common_patterns:
                matches = [m for m in all_modules if pattern in m.lower()]
                fallback_modules.extend(matches[:2])
            
            if fallback_modules:
                logger.info(f"🎯 Usando módulos detectados automaticamente: {fallback_modules[:4]}")
                return fallback_modules[:4]
            
            linear_modules = [m for m in all_modules if 'linear' in m.lower() or 'dense' in m.lower()]
            if linear_modules:
                logger.info(f"🎯 Usando módulos lineares: {linear_modules[:2]}")
                return linear_modules[:2]
            
            logger.warning("⚠️ Não foi possível detectar módulos automaticamente, usando padrão básico")
            return ["c_attn"]
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na detecção automática de módulos: {e}")
            return ["c_attn"]
    
    def _load_zip_model(self, model_path: str):
        """Carrega modelo de arquivo ZIP"""
        try:
            import tempfile
            
            temp_dir = tempfile.mkdtemp(prefix="zip_model_")
            
            with zipfile.ZipFile(model_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            extracted_files = list(Path(temp_dir).rglob("*"))
            
            gguf_files = [f for f in extracted_files if f.suffix.lower() == '.gguf']
            if gguf_files:
                logger.info(f"📄 Encontrado GGUF no ZIP: {gguf_files[0]}")
                self._convert_gguf_to_hf(str(gguf_files[0]))
                return
            
            safetensors_files = [f for f in extracted_files if f.suffix.lower() == '.safetensors']
            if safetensors_files:
                logger.info(f"🔒 Encontrado SafeTensors no ZIP: {safetensors_files[0]}")
                self._load_safetensors_model(str(safetensors_files[0]))
                return
            
            pytorch_files = [f for f in extracted_files if f.suffix.lower() in ['.bin', '.pt', '.pth']]
            if pytorch_files:
                logger.info(f"🔥 Encontrado PyTorch no ZIP: {pytorch_files[0]}")
                self._load_pytorch_model(str(pytorch_files[0]))
                return
            
            config_files = [f for f in extracted_files if f.name == 'config.json']
            if config_files:
                hf_dir = config_files[0].parent
                logger.info(f"🤗 Encontrado HuggingFace no ZIP: {hf_dir}")
                self._load_huggingface_model(str(hf_dir))
                return
            
            raise Exception("Nenhum formato de modelo reconhecido encontrado no ZIP")
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar ZIP: {e}")
            raise
        finally:
            if 'temp_dir' in locals() and Path(temp_dir).exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _load_huggingface_model(self, model_path: str):
        """Carrega modelo HuggingFace - CUDA FORÇADO"""
        if not HAS_TORCH:
            raise ImportError("PyTorch não disponível")
            
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True,
            use_fast=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # FORÇAR CUDA
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="cuda",
            trust_remote_code=True,
            low_cpu_mem_usage=False
        )
        self.model = self.model.cuda()
    
    def _load_safetensors_model(self, model_path: str):
        """Carrega modelo SafeTensors - CUDA FORÇADO"""
        base_model_name = self._detect_model_type(model_path)
        logger.info(f"Base model: {base_model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, 
            trust_remote_code=True,
            use_fast=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # FORÇAR CUDA
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            device_map="cuda",
            trust_remote_code=True,
            low_cpu_mem_usage=False
        )
        
        if HAS_SAFETENSORS:
            from safetensors import safe_open
            state_dict = {}
            with safe_open(model_path, framework="pt", device="cuda") as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key)
            
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            if missing_keys:
                logger.warning(f"⚠️ Chaves faltando: {len(missing_keys)}")
            if unexpected_keys:
                logger.warning(f"⚠️ Chaves inesperadas: {len(unexpected_keys)}")
        
        self.model = self.model.cuda()
        logger.info("✓ SafeTensors carregado na GPU")
    
    def _load_pytorch_model(self, model_path: str):
        """Carrega modelo PyTorch - CUDA FORÇADO"""
        base_model_name = self._detect_model_type(model_path)
        logger.info(f"Base model: {base_model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, 
            trust_remote_code=True,
            use_fast=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # FORÇAR CUDA
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            device_map="cuda",
            trust_remote_code=True,
            low_cpu_mem_usage=False
        )
        
        checkpoint = torch.load(model_path, map_location='cuda', weights_only=False)
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
        else:
            state_dict = checkpoint
        
        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            logger.warning(f"⚠️ Chaves faltando: {len(missing_keys)}")
        if unexpected_keys:
            logger.warning(f"⚠️ Chaves inesperadas: {len(unexpected_keys)}")
        
        self.model = self.model.cuda()
        logger.info("✓ PyTorch carregado na GPU")
    
    def _load_usbabc_model(self, model_path: str):
        """Carrega modelo USBABC - CUDA FORÇADO"""
        logger.info("🎯 Carregando modelo USBABC customizado na GPU...")
        
        try:
            from modeling_usbabc import USBABCForCausalLM, USBABCConfig
            from transformers import AutoTokenizer
            
            if os.path.isdir(model_path):
                logger.info("📁 Carregando modelo USBABC de diretório HuggingFace...")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    use_fast=False
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                # FORÇAR CUDA
                self.model = USBABCForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map="cuda",
                    trust_remote_code=True,
                    low_cpu_mem_usage=False
                )
                
            elif model_path.endswith('.gguf'):
                logger.info("📄 Carregando modelo USBABC GGUF...")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    trust_remote_code=True,
                    use_fast=False
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                config = USBABCConfig(
                    vocab_size=22000,
                    hidden_size=256,
                    intermediate_size=1376,
                    num_hidden_layers=8,
                    num_attention_heads=8,
                    num_key_value_heads=8,
                    max_position_embeddings=2048,
                    rms_norm_eps=1e-5,
                    rope_theta=10000.0,
                    torch_dtype=torch.float16
                )
                
                self.model = USBABCForCausalLM(config)
                logger.warning("⚠️ GGUF USBABC: Usando inicialização aleatória (TODO: implementar conversão)")
                
                # FORÇAR CUDA
                self.model = self.model.cuda()
                
            else:
                logger.info("📄 Carregando modelo USBABC de arquivo único...")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    trust_remote_code=True,
                    use_fast=False
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                config = USBABCConfig(
                    vocab_size=22000,
                    hidden_size=256,
                    intermediate_size=1376,
                    num_hidden_layers=8,
                    num_attention_heads=8,
                    num_key_value_heads=8,
                    max_position_embeddings=2048,
                    rms_norm_eps=1e-5,
                    rope_theta=10000.0,
                    torch_dtype=torch.float16
                )
                
                self.model = USBABCForCausalLM(config)
                
                if model_path.endswith('.safetensors') and HAS_SAFETENSORS:
                    logger.info("📥 Carregando pesos do SafeTensors...")
                    from safetensors import safe_open
                    with safe_open(model_path, framework="pt", device="cuda") as f:
                        state_dict = {}
                        for key in f.keys():
                            state_dict[key] = f.get_tensor(key)
                else:
                    logger.info("📥 Carregando pesos do PyTorch...")
                    checkpoint = torch.load(model_path, map_location='cuda', weights_only=False)
                    if isinstance(checkpoint, dict):
                        state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
                    else:
                        state_dict = checkpoint
                
                missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    logger.warning(f"⚠️ Chaves faltando: {len(missing_keys)}")
                if unexpected_keys:
                    logger.warning(f"⚠️ Chaves inesperadas: {len(unexpected_keys)}")
                
                # FORÇAR CUDA
                self.model = self.model.cuda()
            
            logger.info("✅ Modelo USBABC carregado com sucesso na GPU!")
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar modelo USBABC: {e}")
            logger.error("🔄 Tentando fallback para TinyLlama...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                trust_remote_code=True,
                use_fast=False
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # FORÇAR CUDA
            self.model = AutoModelForCausalLM.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                torch_dtype=torch.float16,
                device_map="cuda",
                trust_remote_code=True,
                low_cpu_mem_usage=False
            )
            self.model = self.model.cuda()
    
    def _analyze_json_structure(self, data: List[dict]) -> Dict:
        """Analisa estrutura do JSON para detectar campos"""
        logger.info("=" * 60)
        logger.info("🔍 ANALISANDO ESTRUTURA DO JSON")
        logger.info("=" * 60)
        
        all_keys = set()
        for item in data[:10]:
            all_keys.update(item.keys())
        
        logger.info(f"📋 Campos encontrados: {sorted(all_keys)}")
        
        input_candidates = []
        output_candidates = []
        
        for key in all_keys:
            key_lower = key.lower()
            
            if any(word in key_lower for word in ['input', 'pergunta', 'question', 'prompt', 'texto', 'text', 'consulta', 'query', 'user', 'usuario']):
                input_candidates.append(key)
            
            if any(word in key_lower for word in ['output', 'resposta', 'answer', 'completion', 'response', 'resultado', 'result', 'assistant']):
                output_candidates.append(key)
        
        logger.info(f"📥 Campos de ENTRADA detectados: {input_candidates}")
        logger.info(f"📤 Campos de SAÍDA detectados: {output_candidates}")
        
        if data:
            logger.info("=" * 60)
            logger.info("📄 EXEMPLO DO PRIMEIRO ITEM:")
            logger.info("=" * 60)
            example = data[0]
            for key, value in example.items():
                value_str = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                logger.info(f"  • {key}: {value_str}")
            logger.info("=" * 60)
        
        return {
            'all_keys': all_keys,
            'input_candidates': input_candidates,
            'output_candidates': output_candidates
        }
    
    def _format_item(self, item: dict) -> str:
        """Formata item - VERSÃO MELHORADA com mais opções"""
        
        if 'instruction' in item and 'output' in item:
            inp = item.get('input', '')
            full_input = f"{item['instruction']}\n{inp}".strip()
            return f"<|user|>\n{full_input}</s>\n<|assistant|>\n{item['output']}</s>"
        
        if 'prompt' in item and 'completion' in item:
            return f"<|user|>\n{item['prompt']}</s>\n<|assistant|>\n{item['completion']}</s>"
        
        if 'input' in item and 'output' in item:
            return f"<|user|>\n{item['input']}</s>\n<|assistant|>\n{item['output']}</s>"
        
        if 'question' in item and 'answer' in item:
            return f"<|user|>\n{item['question']}</s>\n<|assistant|>\n{item['answer']}</s>"
        
        if 'pergunta' in item and 'resposta' in item:
            return f"<|user|>\n{item['pergunta']}</s>\n<|assistant|>\n{item['resposta']}</s>"
        
        if 'consulta' in item and 'resultado' in item:
            return f"<|user|>\n{item['consulta']}</s>\n<|assistant|>\n{item['resultado']}</s>"
        
        if 'texto' in item and 'resposta' in item:
            return f"<|user|>\n{item['texto']}</s>\n<|assistant|>\n{item['resposta']}</s>"
        
        if 'user' in item and 'assistant' in item:
            return f"<|user|>\n{item['user']}</s>\n<|assistant|>\n{item['assistant']}</s>"
        
        if 'text' in item and isinstance(item['text'], str) and len(item['text']) > 20:
            return item['text']
        
        keys = list(item.keys())
        if len(keys) >= 2:
            potential_input = None
            potential_output = None
            
            for key in keys:
                value = str(item[key])
                if len(value) > 10:
                    if potential_input is None:
                        potential_input = value
                    elif potential_output is None:
                        potential_output = value
                        break
            
            if potential_input and potential_output:
                logger.info(f"⚠️ Usando campos genéricos: '{keys[0]}' -> '{keys[1]}'")
                return f"<|user|>\n{potential_input}</s>\n<|assistant|>\n{potential_output}</s>"
        
        return None
    
    def prepare_dataset(self, data_path: str):
        """Prepara dataset com análise automática"""
        try:
            if not data_path:
                raise ValueError("Caminho do arquivo de dados é obrigatório")

            logger.info(f"📂 Carregando: {data_path}")

            with open(data_path, 'r', encoding='utf-8') as f:
                if data_path.endswith('.json'):
                    data = json.load(f)
                    if not isinstance(data, list):
                        data = [data]
                else:
                    data = [json.loads(line) for line in f if line.strip()]
            
            MAX_SAMPLES = 5000
            if len(data) > MAX_SAMPLES:
                logger.warning(f"⚠️ Limitando de {len(data)} para {MAX_SAMPLES} exemplos")
                data = data[:MAX_SAMPLES]
            
            logger.info(f"📊 Total: {len(data)} exemplos")
            
            self._analyze_json_structure(data)
            
            formatted = []
            rejected = 0
            
            for i, item in enumerate(data):
                text = self._format_item(item)
                if text and len(text.strip()) > 20:
                    formatted.append({'text': text})
                else:
                    rejected += 1
                    if rejected <= 3:
                        logger.warning(f"⚠️ Item {i+1} rejeitado (muito curto ou formato inválido)")
            
            logger.info("=" * 60)
            logger.info(f"✓ Aceitos: {len(formatted)} exemplos")
            logger.info(f"✗ Rejeitados: {rejected} exemplos")
            logger.info("=" * 60)
            
            if not formatted:
                logger.error("=" * 60)
                logger.error("❌ NENHUM DADO VÁLIDO ENCONTRADO!")
                logger.error("=" * 60)
                logger.error("🔧 SOLUÇÕES:")
                logger.error("1. Verifique se o JSON tem um dos formatos:")
                logger.error("   • {'instruction': '...', 'output': '...'}")
                logger.error("   • {'prompt': '...', 'completion': '...'}")
                logger.error("   • {'input': '...', 'output': '...'}")
                logger.error("   • {'question': '...', 'answer': '...'}")
                logger.error("   • {'pergunta': '...', 'resposta': '...'}")
                logger.error("   • {'text': '...'}")
                logger.error("2. Cada campo deve ter pelo menos 20 caracteres")
                logger.error("3. Verifique o exemplo acima para ver a estrutura real")
                logger.error("=" * 60)
                raise ValueError("Nenhum dado válido - verifique estrutura do JSON")
            
            dataset = Dataset.from_list(formatted)
            
            def tokenize(examples):
                max_len = self.config.get('training', {}).get('max_length', 512)
                return self.tokenizer(
                    examples['text'],
                    truncation=True,
                    max_length=max_len,
                    padding='max_length',
                    return_tensors=None,
                    return_token_type_ids=False
                )
            
            self.dataset = dataset.map(
                tokenize,
                batched=True,
                remove_columns=dataset.column_names,
                desc="Tokenizando"
            )
            
            logger.info(f"✓ Dataset pronto: {len(self.dataset)} exemplos")
            
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            logger.error(f"❌ Erro no dataset: {e}")
            raise
    
    def train(self) -> Dict:
        """Treina de forma otimizada - CUDA FORÇADO"""
        try:
            logger.info("=" * 60)
            logger.info("INICIANDO TREINAMENTO OTIMIZADO (GPU)")
            logger.info(f"🚀 GPU ATIVA: {torch.cuda.get_device_name(0)}")
            logger.info(f"💾 Memória GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
            logger.info("=" * 60)
            
            # GARANTIR QUE O MODELO ESTÁ NA GPU
            if self.model is not None:
                self.model = self.model.cuda()
                logger.info(f"✓ Modelo confirmado na GPU: {next(self.model.parameters()).device}")
            
            training_cfg = self.config.get('training', {})
            
            training_args = TrainingArguments(
                output_dir=self.adapter_dir,
                num_train_epochs=training_cfg.get('epochs', 2),
                per_device_train_batch_size=training_cfg.get('batch_size', 2),
                gradient_accumulation_steps=training_cfg.get('gradient_accumulation_steps', 4),
                learning_rate=training_cfg.get('learning_rate', 2e-4),
                logging_steps=training_cfg.get('logging_steps', 5),
                save_steps=99999,
                save_total_limit=1,
                save_only_model=True,
                optim="paged_adamw_8bit",
                fp16=True,
                bf16=False,
                max_grad_norm=0.3,
                warmup_ratio=training_cfg.get('warmup_steps', 5) / len(self.dataset) if len(self.dataset) > 0 else 0.03,
                group_by_length=True,
                lr_scheduler_type="cosine",
                report_to="none",
                disable_tqdm=False,
                remove_unused_columns=False,
                no_cuda=False,  # GARANTIR QUE CUDA ESTÁ HABILITADO
                use_cpu=False,  # GARANTIR QUE CPU NÃO SERÁ USADA
                dataloader_pin_memory=True,  # Otimização para GPU
                dataloader_num_workers=0  # Evitar multiprocessing que pode usar CPU
            )
            
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset,
                tokenizer=self.tokenizer,
                data_collator=DataCollatorForLanguageModeling(self.tokenizer, mlm=False)
            )
            
            logger.info("🚀 Começando o treinamento na GPU...")
            trainer.train()
            logger.info("✅ Treinamento concluído.")
            
            trainer.model.save_pretrained(self.adapter_dir)
            self.tokenizer.save_pretrained(self.adapter_dir)
            logger.info(f"✓ Adaptador LoRA salvo em: {self.adapter_dir}")
            
            output_path = self.config.get('training', {}).get('output_model_path', 'modelos/modelo_treinado.gguf')
            self.save_model(output_path=output_path)
            
            return trainer.state.log_history
            
        except Exception as e:
            logger.error(f"❌ Erro durante o treinamento: {e}")
            raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    def save_model(self, output_path: str = None):
        """Salva o modelo final com fusão LoRA - CUDA FORÇADO"""
        temp_merged_hf_dir = Path("temp_merged_final")
        
        try:
            logger.info("=" * 60)
            logger.info("INICIANDO SALVAMENTO E FUSÃO DO MODELO (GPU)")
            logger.info("=" * 60)
            
            if isinstance(self.model, PeftModel):
                logger.info("🔥 Fundindo pesos LoRA no modelo base (Merge and Unload)...")
                self.model = self.model.merge_and_unload()
                # Garantir que está na GPU após merge
                self.model = self.model.cuda()
                logger.info("✅ Fusão concluída. Modelo 'engordado' na GPU.")
            else:
                logger.warning("⚠️ Modelo não é um PeftModel. Pulando fusão.")
            
            output_path = output_path or self.config.get('training', {}).get('output_model_path', 'modelos/modelo_treinado.gguf')
            output_path = Path(output_path)
            
            temp_merged_hf_dir.mkdir(exist_ok=True)
            
            logger.info(f"💾 Salvando modelo fundido em formato HuggingFace temporário: {temp_merged_hf_dir}")
            self.model.save_pretrained(temp_merged_hf_dir)
            self.tokenizer.save_pretrained(temp_merged_hf_dir)
            
            if output_path.suffix.lower() == '.gguf':
                logger.info(f"🔄 Tentando conversão para GGUF: {output_path}")
                
                try:
                    temp_llama_dir = Path("temp_merged_final_llama")
                    if temp_llama_dir.exists():
                        shutil.rmtree(temp_llama_dir)
                    shutil.copytree(temp_merged_hf_dir, temp_llama_dir)
                    
                    config_path = temp_llama_dir / "config.json"
                    if config_path.exists():
                        import json
                        with open(config_path, 'r') as f:
                            config = json.load(f)
                        
                        config["architectures"] = ["LlamaForCausalLM"]
                        config["model_type"] = "llama"
                        
                        with open(config_path, 'w') as f:
                            json.dump(config, f, indent=2)
                        
                        logger.info("🔧 Configuração ajustada para conversão GGUF")
                    
                    from create_usbabc_model import convert_to_gguf
                    gguf_path = convert_to_gguf(str(temp_llama_dir))
                    
                    if gguf_path and Path(gguf_path).exists():
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(gguf_path, output_path)
                        
                        size_mb = output_path.stat().st_size / (1024**2)
                        logger.info("=" * 60)
                        logger.info("✅ CONVERSÃO PARA GGUF CONCLUÍDA COM SUCESSO!")
                        logger.info(f"✓ Modelo salvo em: {output_path}")
                        logger.info(f"✓ Tamanho do arquivo: {size_mb:.1f} MB")
                        logger.info("=" * 60)
                    else:
                        raise Exception("Conversão GGUF falhou")
                    
                    if temp_llama_dir.exists():
                        shutil.rmtree(temp_llama_dir)

                except Exception as e:
                    logger.error(f"❌ Falha ao converter para GGUF: {e}")
                    logger.warning("⚠️ Salvando o modelo em formato HuggingFace como fallback.")
                    fallback_path = output_path.with_suffix('.hf')
                    if fallback_path.exists():
                        shutil.rmtree(fallback_path)
                    shutil.copytree(temp_merged_hf_dir, fallback_path)
                    logger.info(f"✓ Modelo de fallback salvo em: {fallback_path}")
            
            else:
                logger.info(f"💾 Salvando modelo fundido em formato HuggingFace em: {output_path}")
                shutil.copytree(temp_merged_hf_dir, output_path, dirs_exist_ok=True)
                logger.info(f"✓ Modelo salvo em: {output_path}")

        except Exception as e:
            logger.error(f"❌ Ocorreu um erro inesperado durante o salvamento do modelo: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            logger.info("🧹 Limpando diretórios temporários...")
            if temp_merged_hf_dir.exists():
                shutil.rmtree(temp_merged_hf_dir)
            if Path(self.adapter_dir).exists():
                shutil.rmtree(self.adapter_dir)
            logger.info("✓ Limpeza concluída.")
            
            # Limpar memória GPU
            gc.collect()
            torch.cuda.empty_cache()


def main():
    """Função principal de execução - CUDA FORÇADO"""
    try:
        # Verificação inicial de CUDA
        if not torch.cuda.is_available():
            logger.error("=" * 60)
            logger.error("❌ ERRO CRÍTICO: CUDA NÃO DISPONÍVEL")
            logger.error("=" * 60)
            logger.error("Este sistema requer GPU NVIDIA com CUDA.")
            logger.error("Verifique:")
            logger.error("1. GPU NVIDIA instalada")
            logger.error("2. Drivers NVIDIA atualizados")
            logger.error("3. PyTorch com CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu118")
            logger.error("=" * 60)
            return
        
        data_path = Path("/home/ubuntu/upload/pasted_content.txt")
        if not data_path.exists():
            data_path = Path("dados/data.json")
            if not data_path.exists():
                logger.error("❌ Arquivo de dados não encontrado. Certifique-se de que 'pasted_content.txt' ou 'dados/data.json' existe.")
                return

        system = AITrainingSystem()
        
        model_to_load = system.config.get('training', {}).get('base_model_path', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0')
        
        system.load_model(model_to_load)
        system.prepare_dataset(str(data_path))
        system.train()
        
        logger.info("🎉 Processo concluído com sucesso!")

    except Exception as e:
        logger.error(f"❌ Falha crítica na execução: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Limpeza final de memória GPU
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("✓ Memória GPU liberada")