# src/main.py

import time
import os
import numpy as np
from camera_handler import CameraStream
from object_detector import ObjectDetector
from image_comparator import ImageComparator
from user_interface import UserInterface
# Supondo que seu modelo de anomalia possa ser carregado de um arquivo
# import anomaly_model_loader 

# --- CONFIGURAÇÃO ---
CAMERA_URL = "http://SEU_IP_AQUI:8080/video"
PERSON_MODEL_PATH = "../models/object_detection/person_detector.pt"
WHITEBOARD_MODEL_PATH = "../models/object_detection/whiteboard_detector.pt"
REFERENCE_IMAGES_DIR = "../models/reference_images/"
ANOMALY_MODEL_PATH = "../models/anomaly_detector/seu_modelo.pkl" # Exemplo
NO_PERSON_TIMEOUT_SECONDS = 300 # 5 minutos

# --- INICIALIZAÇÃO DOS MÓDULOS ---
# stream = CameraStream(CAMERA_URL)
# person_detector = ObjectDetector(PERSON_MODEL_PATH)
# whiteboard_detector = ObjectDetector(WHITEBOARD_MODEL_PATH)
# comparator = ImageComparator()
# ui = UserInterface()
# anomaly_model = anomaly_model_loader.load(ANOMALY_MODEL_PATH)

def get_best_comparison_vector(current_image, reference_dir):
    """
    Compara a imagem atual com todas as imagens de referência e retorna
    o vetor de características da melhor correspondência.
    """
    reference_files = [os.path.join(reference_dir, f) for f in os.listdir(reference_dir)]
    best_vector = None
    # Usaremos o LPIPS como métrica principal para decidir o "melhor"
    # Valores menores são melhores.
    lowest_lpips = float('inf')

    for ref_path in reference_files:
        # ref_image = cv2.imread(ref_path) # Supondo que o comparator lide com isso
        
        # Calcula as 4 métricas
        # A ordem deve ser consistente: [ssim, lpips, hist, mse]
        ssim, lpips, hist, mse = ImageComparator.compare_images(current_image, ref_path)
        
        if lpips < lowest_lpips:
            lowest_lpips = lpips
            best_vector = [ssim, lpips, hist, mse]
            
    return np.array(best_vector).reshape(1, -1) # Formato para o modelo (ex: [[v1, v2, v3, v4]])

def main_loop():
    """
    Loop principal que orquestra o sistema.
    """
    last_person_detected_time = time.time()

    print("Sistema iniciado. Monitorando a sala...")
    # while stream.is_running():
    #     frame = stream.read_frame()
    #     if frame is None:
    #         continue

    #     # 1. Fase de Monitoramento
    #     if person_detector.detects_object(frame):
    #         last_person_detected_time = time.time()
        
    #     time_since_last_person = time.time() - last_person_detected_time

    #     # 2. Fase de Gatilho
    #     if time_since_last_person > NO_PERSON_TIMEOUT_SECONDS:
    #         print("Nenhuma pessoa detectada por 5 minutos. Verificando o quadro...")
            
    #         # 3. Captura e Detecção do Quadro
    #         whiteboard_image = whiteboard_detector.crop_object(frame)
            
    #         if whiteboard_image is not None:
    #             # 4. Cálculo do Vetor de Características
    #             feature_vector = get_best_comparison_vector(whiteboard_image, REFERENCE_IMAGES_DIR)
                
    #             # 5. Predição da Anomalia
    #             is_anomaly = anomaly_model.predict(feature_vector)[0] # Pega o primeiro resultado
                
    #             # 6. Interação (Human-in-the-Loop)
    #             if is_anomaly:
    #                 print("Modelo detectou uma anomalia potencial.")
    #                 is_real_anomaly = ui.ask_user(whiteboard_image)
                    
    #                 if is_real_anomaly:
    #                     ui.save_anomaly(whiteboard_image)
    #                     print("Anomalia confirmada e registrada.")
    #                 else:
    #                     ui.add_to_references(whiteboard_image, REFERENCE_IMAGES_DIR)
    #                     print("Feedback recebido. Imagem adicionada como nova referência.")
                
    #             else:
    #                 print("Quadro verificado. Nenhuma anomalia detectada.")

    #         # Reseta o timer para não verificar repetidamente
    #         last_person_detected_time = time.time() 
        
        # Pequena pausa para não sobrecarregar a CPU
        # time.sleep(1) 

if __name__ == "__main__":
    # O código real seria descomentado
    print("Este é um esqueleto do fluxo principal. Implemente os módulos para executar.")
    # main_loop()