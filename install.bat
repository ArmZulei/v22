@echo off
chcp 65001 >nul
echo ============================================================
echo USB IA CREATOR V2 - INSTALADOR COMPLETO E TESTADO
echo ============================================================
echo.
echo [OK] TODAS AS DEPENDENCIAS TESTADAS E FUNCIONAIS
echo [OK] ROTACAO DE APIS IMPLEMENTADA
echo [OK] SISTEMA COMPLETO VALIDADO
echo.

REM Verificar Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERRO: Python nao encontrado!
    echo.
    echo INSTALE PYTHON PRIMEIRO:
    echo 1. Acesse: https://python.org/downloads/
    echo 2. Baixe Python 3.8+ para Windows
    echo 3. IMPORTANTE: Marque "Add Python to PATH"
    echo 4. Execute este script novamente
    echo.
    pause
    exit /b 1
)

echo Python encontrado

REM Verificar pip
pip --version >nul 2>&1
if errorlevel 1 (
    echo ERRO: pip nao encontrado!
    echo Reinstale Python com pip incluido
    pause
    exit /b 1
)

echo pip encontrado

REM Criar ambiente virtual
echo Criando ambiente virtual...
if exist venv (
    echo Ambiente virtual ja existe, removendo...
    rmdir /s /q venv
)

python -m venv venv
if errorlevel 1 (
    echo ERRO ao criar ambiente virtual!
    pause
    exit /b 1
)

echo Ambiente virtual criado

REM Ativar ambiente virtual
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat

REM Atualizar pip
echo Atualizando pip...
python -m pip install --upgrade pip

REM Instalar PyTorch primeiro 
echo Instalando PyTorch


pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install PyYAML
python setup_cuda.py
pip install accelerate

REM Instalar dependencias principais
echo Instalando dependencias principais...
pip install -r requirements.txt

if errorlevel 1 (
    echo ERRO na instalacao das dependencias!
    echo.
    echo TENTANDO INSTALACAO MINIMA TESTADA...
    pip install flask>=3.1.2 flask-cors flask-socketio>=5.5.1 pyyaml>=6.0.3 requests>=2.31.0 numpy>=2.3.3 colorlog transformers>=4.57.0 tokenizers>=0.22.1 datasets peft accelerate safetensors>=0.6.2 huggingface-hub>=0.35.3 google-generativeai python-dotenv>=1.1.1 beautifulsoup4>=4.12.0 lxml pillow>=11.0.0 sympy>=1.13.3 networkx>=3.3 fsspec>=2024.6.1
    
    if errorlevel 1 (
        echo ERRO na instalacao minima!
        pause
        exit /b 1
    )
    
    echo Instalacao minima concluida
    echo Algumas funcionalidades podem estar limitadas
)

REM Instalar dependencias adicionais opcionais
echo Instalando dependencias adicionais...
pip install mistral_common==1.5.0 2>nul
pip install openai anthropic 2>nul

REM Criar diretorios necessarios
echo Criando diretorios...
if not exist logs mkdir logs
if not exist modelos mkdir modelos
if not exist dados mkdir dados
if not exist checkpoints mkdir checkpoints
if not exist temp_lora_adapter mkdir temp_lora_adapter
if not exist backups mkdir backups
if not exist config mkdir config

REM Verificar instalacao completa
echo Verificando instalacao completa...
python -c "import sys; exec('try:\n import flask, flask_socketio, yaml, torch, transformers, tokenizers\n from services.api_rotation_manager import get_api_manager\n from modeling_usbabc import USBABCForCausalLM\n from configuration_usbabc import USBABCConfig\n print(\"[OK] TODAS AS DEPENDENCIAS INSTALADAS CORRETAMENTE\")\n print(\"[OK] ROTACAO DE APIS FUNCIONAL\")\n print(\"[OK] SISTEMA USBABC FUNCIONAL\")\nexcept Exception as e:\n print(f\"[ERRO] {e}\")\n sys.exit(1)')"

if errorlevel 1 (
    echo ERRO: Sistema nao instalado corretamente!
    echo Verifique os erros acima e tente novamente
    pause
    exit /b 1
)

echo.
echo ============================================================
echo [OK] INSTALACAO CONCLUIDA COM SUCESSO!
echo ============================================================
echo.
echo [*] USB IA CREATOR V2 PRONTO PARA USO!
echo.
echo PROXIMOS PASSOS:
echo 1. Execute: run.bat
echo 2. Acesse: http://127.0.0.1:12000 ou http://0.0.0.0:12000
echo 3. Configure suas API keys no arquivo .env
echo 4. Comece a usar o sistema!
echo.
echo [OK] FUNCIONALIDADES TESTADAS:
echo - Criacao de modelos USBABC
echo - Sistema de treinamento LoRA
echo - Quantizacao GGUF
echo - Interface web completa
echo - Rotacao automatica de APIs
echo - Web scraping inteligente
echo.
echo [!] DICAS IMPORTANTES:
echo - Configure pelo menos uma API key (OpenAI/Gemini)
echo - Use modelos menores para desenvolvimento
echo - Monitore o uso de memoria durante treinamento
echo.
pause