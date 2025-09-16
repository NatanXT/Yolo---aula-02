# Yolo---aula-02
Implementar código com visão computacional e yolo


# Criar e ativar a venv
Windows (PowerShell):

python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip

macOS/Linux:

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip


# Instalar dependências
Com a venv ativa: 

pip install ultralytics opencv-python


# Rodar na pasta default (image/)
python conta_lote.py --modelo yolov8n.pt --conf 0.5 --mostrar


# Ou apontando outra pasta e sem abrir janelas
python conta_lote.py --pasta image --modelo yolov8n.pt --alvos person,cat --conf 0.5 --mostrar


# só pessoas
python conta_lote.py --alvos person


# só gatos
python conta_lote.py --alvos cat

# Sem abrir janelas e salvando em pasta específica
python conta_lote.py --pasta image --alvos person,cat --saida image/_out --conf 0.45
