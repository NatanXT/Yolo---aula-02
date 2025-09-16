"""
Conta pessoas e gatos em todas as imagens de uma pasta usando YOLOv8 (Ultralytics).

- Lê os arquivos de imagem de uma pasta (./image por padrão)
- Detecta classes-alvo (default: person,cat)
- Gera cópias anotadas em <pasta>/_out
- Salva um CSV com as contagens por arquivo

Requisitos:
  pip install ultralytics opencv-python
"""
# Em caso de dúvida de execução, ver README.

from pathlib import Path
import argparse
import csv
import cv2
from ultralytics import YOLO

# Extensões de arquivo suportadas
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Paleta (BGR) por classe alvo
COLOR_PAL = {
    "person": (40, 200, 40),     # verde
    "cat":    (0, 165, 255),     # laranja
}

def parse_alvos(s: str) -> list[str]:
    """Converte 'person,cat' -> ['person','cat'] (normalizado)."""
    return [t.strip().lower() for t in s.split(",") if t.strip()]

def contar_em_imagem(
    model: YOLO,
    img_path: Path,
    alvos: list[str],
    conf: float = 0.5
) -> tuple[dict, "cv2.Mat"]:
    """
    Executa a detecção em uma única imagem e retorna:
      - counts: dict {classe: quantidade} SOMENTE para as classes em `alvos`
      - imagem_anotada: cópia da imagem com boxes e rótulos

    Obs.: Ultralytics aplica NMS internamente.
    """
    res = model(str(img_path), conf=conf, verbose=False)[0]

    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {img_path}")

    counts = {cls: 0 for cls in alvos}

    # Sem detecções
    if res.boxes is None or len(res.boxes) == 0:
        titulo = "  |  ".join([f"{cls.title()}: {counts[cls]}" for cls in alvos])
        cv2.putText(img, titulo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return counts, img

    names = res.names              # id -> nome da classe
    boxes = res.boxes
    classes = boxes.cls.int().tolist()

    # Índices das detecções que pertencem às classes-alvo
    idx_keep = [i for i, c in enumerate(classes) if names.get(int(c), "").lower() in alvos]

    # Conta por classe e desenha boxes
    for i in idx_keep:
        cls_name = names.get(int(classes[i]), "").lower()
        counts[cls_name] = counts.get(cls_name, 0) + 1

        x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
        conf_i = float(boxes.conf[i])

        color = COLOR_PAL.get(cls_name, (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{cls_name} {conf_i:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Título com contagens agregadas na ordem dos alvos
    titulo = "  |  ".join([f"{cls.title()}: {counts.get(cls,0)}" for cls in alvos])
    cv2.putText(img, titulo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    return counts, img


def main():
    """
    Exemplo:
      python conta_lote.py --pasta image --modelo yolov8n.pt --alvos person,cat --conf 0.5 --mostrar
    """
    ap = argparse.ArgumentParser(description="Conta classes (ex.: person, cat) em todas as imagens de uma pasta")
    ap.add_argument("--pasta", default="image", help="Pasta com imagens (default: image)")
    ap.add_argument("--modelo", default="yolov8n.pt", help="Caminho do modelo YOLO (default: yolov8n.pt)")
    ap.add_argument("--alvos", default="person,cat", help="Lista de classes alvo separadas por vírgula (default: person,cat)")
    ap.add_argument("--conf", type=float, default=0.5, help="Confiança mínima (default: 0.5)")
    ap.add_argument("--saida", default=None, help="Pasta de saída para imagens anotadas (default: <pasta>/_out)")
    ap.add_argument("--mostrar", action="store_true", help="Mostra cada imagem anotada na tela")
    args = ap.parse_args()

    pasta = Path(args.pasta)
    assert pasta.exists() and pasta.is_dir(), f"Pasta não encontrada: {pasta}"

    alvos = parse_alvos(args.alvos)
    assert len(alvos) > 0, "Defina ao menos uma classe em --alvos (ex.: person,cat)"

    out_dir = Path(args.saida) if args.saida else (pasta / "_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Carrega o modelo UMA vez
    model = YOLO(args.modelo)

    # Coleta imagens (recursivo) em ordem estável
    imagens = [p for p in sorted(pasta.rglob("*")) if p.suffix.lower() in EXTS]
    if not imagens:
        print(f"Nenhuma imagem encontrada em: {pasta}")
        return

    # CSV com cabeçalho dinâmico conforme `alvos`
    csv_path = out_dir / "resultados.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["arquivo", *alvos, "total"])

        for img_path in imagens:
            try:
                counts, anotada = contar_em_imagem(model, img_path, alvos=alvos, conf=args.conf)
                total = sum(counts.get(cls, 0) for cls in alvos)

                # Log no console
                resumo = ", ".join([f"{cls}={counts.get(cls,0)}" for cls in alvos])
                print(f"{img_path.name}: {resumo} | total={total}")

                # Salva a imagem anotada
                destino = out_dir / f"{img_path.stem}_detec{img_path.suffix}"
                cv2.imwrite(str(destino), anotada)

                # Linha no CSV
                writer.writerow([img_path.name, *[counts.get(cls, 0) for cls in alvos], total])

                # Exibição opcional
                if args.mostrar:
                    cv2.imshow("Anotada", anotada)
                    k = cv2.waitKey(0) & 0xFF
                    if k == 27:  # ESC
                        break

            except Exception as e:
                print(f"Falha em {img_path.name}: {e}")

    if args.mostrar:
        cv2.destroyAllWindows()

    print(f"\nPronto! Imagens anotadas: {out_dir}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
