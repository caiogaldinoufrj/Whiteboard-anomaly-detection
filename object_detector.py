# src/object_detector.py

import cv2
from ultralytics import YOLO

class ObjectDetector:
    """
    Classe para carregar um modelo YOLO e usar para detecção
    e recorte de objetos específicos.
    """
    def __init__(self, model_path):
        """
        Inicializa o detector, carregando o modelo YOLO do caminho especificado.
        """
        try:
            self.model = YOLO(model_path)
            print(f"Modelo YOLO carregado com sucesso de: {model_path}")
        except Exception as e:
            print(f"Erro ao carregar o modelo YOLO: {e}")
            self.model = None

    def detects_object(self, frame, target_class_id):
        """
        Verifica se um objeto de uma classe específica está presente no frame.
        Retorna True se o objeto for encontrado, False caso contrário.
        
        Args:
            frame: A imagem (array numpy) a ser analisada.
            target_class_id: O ID da classe a ser procurada (ex: 0 para 'person' no COCO).
        """
        if self.model is None:
            return False
            
        # Roda a predição no frame
        results = self.model(frame, verbose=False) # verbose=False para não poluir o terminal
        
        # Itera sobre os objetos detectados
        for result in results:
            for box in result.boxes:
                if int(box.cls) == target_class_id:
                    return True # Encontrou o objeto
        return False # Não encontrou o objeto

    def crop_object(self, frame, target_class_id):
        """
        Detecta um objeto de uma classe específica e retorna a imagem recortada.
        Se múltiplos objetos da mesma classe forem encontrados, ele retorna o maior.
        
        Args:
            frame: A imagem (array numpy) a ser analisada.
            target_class_id: O ID da classe do objeto a ser recortado.
        """
        if self.model is None:
            return None

        results = self.model(frame, verbose=False)
        
        best_box = None
        max_area = 0

        for result in results:
            for box in result.boxes:
                if int(box.cls) == target_class_id:
                    # Calcula a área da caixa (w * h)
                    x1, y1, x2, y2 = box.xyxy[0]
                    area = (x2 - x1) * (y2 - y1)
                    if area > max_area:
                        max_area = area
                        best_box = box.xyxy[0]

        if best_box is not None:
            # Converte coordenadas para inteiros e recorta a imagem
            x1, y1, x2, y2 = map(int, best_box)
            cropped_image = frame[y1:y2, x1:x2]
            return cropped_image
        
        return None # Objeto não encontrado

# --- Bloco de Teste ---
if __name__ == '__main__':
    # Teste usando um modelo YOLOv8 pré-treinado
    # Ele detecta 80 classes do dataset COCO, onde 'person' é a classe 0.
    person_detector = ObjectDetector('../models/object_detection/person_detector.pt') # Use 'yolov8n.pt' se não tiver o seu
    
    # Crie uma imagem de teste ou use uma imagem de um arquivo
    # IMPORTANTE: Coloque uma imagem de teste chamada 'test_image.jpg' na raiz do projeto.
    try:
        test_frame = cv2.imread('../test_image.jpg')
        
        # Teste 1: Detectar se há uma pessoa
        person_found = person_detector.detects_object(test_frame, target_class_id=0)
        print(f"Pessoa encontrada na imagem? {'Sim' if person_found else 'Não'}")

        # Teste 2: Recortar a pessoa (apenas para exemplo, no projeto será o quadro)
        # Supondo que a classe 0 é a que queremos recortar
        cropped = person_detector.crop_object(test_frame, target_class_id=0)

        if cropped is not None:
            print("Objeto recortado com sucesso. Exibindo imagem.")
            cv2.imshow("Original", test_frame)
            cv2.imshow("Recortado", cropped)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("Nenhum objeto da classe alvo foi encontrado para recortar.")
            
    except Exception as e:
        print(f"Erro no bloco de teste: {e}")
        print("Certifique-se de ter o modelo 'yolov8n.pt' e uma 'test_image.jpg' na raiz.")