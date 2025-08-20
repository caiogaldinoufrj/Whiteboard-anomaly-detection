# model_training.py

from ultralytics import YOLO

def main():
    """
    Função principal para treinar o modelo YOLO.
    """
    print("Iniciando o processo de treinamento do modelo YOLO...")

    # 1. Carregar o modelo pré-treinado.
    # A biblioteca 'ultralytics' vai baixar 'yolov8n.pt' automaticamente.
    model = YOLO('yolov8n.pt')
    print("Modelo pré-treinado 'yolov8n.pt' carregado com sucesso.")

    # 2. Caminho para o seu arquivo de configuração do dataset.
    data_yaml_path = 'data/raw/data.yaml'

    # 3. Iniciar o treinamento (fine-tuning).
    print(f"Iniciando o treinamento com o dataset em: {data_yaml_path}")
    
    results = model.train(
        data=data_yaml_path,
        epochs=50,
        imgsz=640,
        # --- ALTERAÇÕES AQUI ---
        # Salva os resultados diretamente na pasta 'models'.
        # Cada treinamento terá sua própria subpasta com nome descritivo.
        project='models',                  
        name='whiteboard_detector_training',
        exist_ok=True
    )

    print("\nTreinamento concluído!")
    print("Resultados salvos na pasta 'models/whiteboard_detector_training'")
    print("O melhor modelo está em: 'models/whiteboard_detector_training/weights/best.pt'")

if __name__ == '__main__':
    main()