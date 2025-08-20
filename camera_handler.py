# src/camera_handler.py

import cv2
import time

class CameraStream:
    """
    Uma classe para gerenciar a conexão e a leitura de frames
    de um stream de vídeo, como uma IP Webcam.
    """
    def __init__(self, stream_url):
        self.stream_url = stream_url
        self.cap = None
        self.connect()

    def connect(self):
        """Tenta (re)conectar ao stream de vídeo."""
        print(f"Tentando conectar a: {self.stream_url}")
        self.cap = cv2.VideoCapture(self.stream_url)
        if not self.cap.isOpened():
            print("Erro: Não foi possível abrir o stream de vídeo.")
            self.cap = None
        else:
            print("Conexão bem-sucedida!")

    def read_frame(self):
        """Lê um único frame do stream."""
        if self.cap is None or not self.cap.isOpened():
            return None, None # Retorna None se não houver conexão

        ret, frame = self.cap.read()
        return ret, frame

    def is_running(self):
        """Verifica se o stream está aberto e funcionando."""
        return self.cap is not None and self.cap.isOpened()

    def release(self):
        """Libera os recursos da câmera."""
        if self.cap:
            self.cap.release()
        print("Stream da câmera liberado.")

# --- Bloco de Teste ---
# Este código só executa quando você roda o arquivo diretamente
if __name__ == '__main__':
    # IMPORTANTE: Substitua pela URL fornecida pelo seu app IP Webcam
    URL = "http://192.168.1.10:8080/video" # Exemplo, use a sua URL

    print("Iniciando teste do CameraStream...")
    camera = CameraStream(URL)

    if camera.is_running():
        while True:
            # Lê um frame da câmera
            ret, frame = camera.read_frame()

            # Se a leitura foi bem-sucedida, mostra o frame
            if ret:
                # Você pode redimensionar a janela se a imagem for muito grande
                # frame_display = cv2.resize(frame, (800, 600)) 
                cv2.imshow('Teste da Camera IP', frame)
            else:
                print("Falha ao ler o frame. Tentando reconectar em 5 segundos...")
                time.sleep(5)
                camera.connect()


            # Espera a tecla 'q' ser pressionada para sair
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Libera os recursos ao finalizar
        camera.release()
        cv2.destroyAllWindows()
    else:
        print("Não foi possível iniciar o teste pois a conexão com a câmera falhou.")