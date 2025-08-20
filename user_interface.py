# src/user_interface.py
import numpy as np
import cv2
import os
from datetime import datetime

class UserInterface:
    """
    Classe para gerenciar a interação com o usuário (Human-in-the-Loop).
    """
    def ask_user(self, image_to_show):
        """
        Mostra uma imagem ao usuário e faz uma pergunta no terminal.
        
        Args:
            image_to_show: A imagem (array numpy) a ser exibida.
            
        Returns:
            True se o usuário responder 's' (sim), False se responder 'n' (não).
        """
        window_name = "Anomalia Detectada - Verifique a Imagem"
        cv2.imshow(window_name, image_to_show)
        
        # Loop para garantir uma resposta válida
        while True:
            answer = input("[PERGUNTA] Ha algo escrito no quadro que nao foi apagado? (s/n): ").lower()
            if answer in ['s', 'sim']:
                cv2.destroyAllWindows()
                return True
            elif answer in ['n', 'nao', 'não']:
                cv2.destroyAllWindows()
                return False
            else:
                print("Resposta inválida. Por favor, digite 's' ou 'n'.")

    def _get_unique_filename(self, prefix='img'):
        """Gera um nome de arquivo único com base na data e hora."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_{timestamp}.jpg"

    def save_anomaly(self, image, log_dir="../data/anomaly_logs/"):
        """Salva uma imagem confirmada como anomalia."""
        os.makedirs(log_dir, exist_ok=True)
        filename = self._get_unique_filename("anomaly")
        filepath = os.path.join(log_dir, filename)
        cv2.imwrite(filepath, image)
        print(f"Anomalia salva em: {filepath}")

    def add_to_references(self, image, reference_dir):
        """Adiciona uma nova imagem ao conjunto de referência."""
        os.makedirs(reference_dir, exist_ok=True)
        filename = self._get_unique_filename("ref")
        filepath = os.path.join(reference_dir, filename)
        cv2.imwrite(filepath, image)
        print(f"Nova imagem de referência salva em: {filepath}")

# --- Bloco de Teste ---
if __name__ == '__main__':
    ui = UserInterface()
    
    # Cria uma imagem preta de teste
    test_img = np.zeros((300, 500, 3), dtype="uint8")
    cv2.putText(test_img, "Isso e um teste?", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    is_anomaly = ui.ask_user(test_img)
    
    if is_anomaly:
        print("Usuário confirmou a anomalia.")
        # ui.save_anomaly(test_img) # Descomente para testar o salvamento
    else:
        print("Usuário negou a anomalia.")
        # ui.add_to_references(test_img, "../models/reference_images/") # Descomente para testar