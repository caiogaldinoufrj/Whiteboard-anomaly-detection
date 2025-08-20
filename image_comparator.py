# src/image_comparator.py

import cv2
import numpy as np
import lpips
import torch
from skimage.metrics import structural_similarity as ssim

class ImageComparator:
    """
    Classe para comparar duas imagens usando um conjunto de métricas:
    MSE, SSIM, Diferença de Histograma e LPIPS.
    """
    def __init__(self, use_gpu=False):
        """
        Inicializa o comparador e o modelo LPIPS.
        """
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        print(f"ImageComparator usando dispositivo: {self.device}")
        self.lpips_model = lpips.LPIPS(net='vgg').to(self.device)

    def _prepare_for_lpips(self, image):
        """
        Converte uma imagem OpenCV (BGR) para o formato de tensor que o LPIPS espera.
        """
        # Converte de BGR para RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Transforma em tensor, normaliza para [-1, 1] e move para o dispositivo
        tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        tensor = (tensor * 2) - 1
        return tensor.unsqueeze(0).to(self.device) # Adiciona dimensão de batch

    def compare_images(self, image_a, image_b):
        """
        Calcula as 4 métricas entre duas imagens.
        
        Args:
            image_a: Imagem atual (array numpy, BGR).
            image_b: Imagem de referência (array numpy, BGR).
            
        Returns:
            Um tupla com (ssim_score, lpips_score, hist_corr, mse_score).
        """
        # 1. Pré-processamento: garantir que as imagens tenham o mesmo tamanho
        height, width, _ = image_a.shape
        image_b = cv2.resize(image_b, (width, height))

        # 2. Converter para escala de cinza para SSIM e MSE
        gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
        
        # --- Cálculo das Métricas ---
        
        # Métrica 1: MSE (Mean Squared Error)
        mse_score = np.mean((gray_a.astype("float") - gray_b.astype("float")) ** 2)

        # Métrica 2: SSIM (Structural Similarity Index)
        ssim_score, _ = ssim(gray_a, gray_b, full=True)

        # Métrica 3: Diferença de Histograma (Correlação)
        hist_a = cv2.calcHist([image_a], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist_a, hist_a, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        hist_b = cv2.calcHist([image_b], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist_b, hist_b, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        hist_corr = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)

        # Métrica 4: LPIPS (Learned Perceptual Image Patch Similarity)
        tensor_a = self._prepare_for_lpips(image_a)
        tensor_b = self._prepare_for_lpips(image_b)
        lpips_score = self.lpips_model(tensor_a, tensor_b).item()

        return ssim_score, lpips_score, hist_corr, mse_score

# --- Bloco de Teste ---
if __name__ == '__main__':
    # Crie duas imagens de teste
    img1 = cv2.imread('../test_image.jpg') # Imagem original
    img2 = cv2.imread('../test_image_modified.jpg') # Uma versão modificada da imagem

    if img1 is not None and img2 is not None:
        comparator = ImageComparator()
        ssim_val, lpips_val, hist_val, mse_val = comparator.compare_images(img1, img2)
        
        print("\n--- Resultado da Comparação ---")
        print(f"SSIM: {ssim_val:.4f} (Quanto mais perto de 1, mais similar)")
        print(f"LPIPS: {lpips_val:.4f} (Quanto menor, mais similar)")
        print(f"Correlação de Histograma: {hist_val:.4f} (Quanto mais perto de 1, mais similar)")
        print(f"MSE: {mse_val:.2f} (Quanto menor, mais similar)")
    else:
        print("Erro: Não foi possível carregar as imagens de teste.")
        print("Certifique-se de ter 'test_image.jpg' e 'test_image_modified.jpg' na raiz.")