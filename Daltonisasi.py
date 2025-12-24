import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

m_rgb_to_lms = np.array([
    [0.3139, 0.6395, 0.0465],
    [0.1554, 0.7579, 0.0867],
    [0.0178, 0.1094, 0.8726]
])

m_lms_to_rgb = np.linalg.inv(m_rgb_to_lms)

m_sim_protan = np.array([
    [0.0, 2.02344, -2.52581],
    [0.0, 1.0,      0.0],
    [0.0, 0.0,      1.0]
])

m_sim_deutan = np.array([
    [1.0,      0.0, 0.0],
    [0.494207, 0.0, 1.24827],
    [0.0,      0.0, 1.0]
])

m_error_shift = np.array([
    [0.0, 0.0, 0.0],  
    [0.7, 1.0, 0.0],  
    [0.7, 0.0, 1.0]   
])

# ==========================================
# FUNGSI UTILITAS ALJABAR LINEAR
# ==========================================

def preprocess_image(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        return np.array(img, dtype=float) / 255.0
    except FileNotFoundError:
        print(f"Error: File '{image_path}' tidak ditemukan.")
        return None

def apply_matrix(img_array, matrix):
    h, w, c = img_array.shape
    
    flat_img = img_array.reshape(-1, c)
    
    transformed_flat = np.dot(flat_img, matrix.T)
    
    return transformed_flat.reshape(h, w, c)

def gamma_correction(img_array, decode=True):
    if decode:
        mask = img_array <= 0.04045
        img_array[mask] /= 12.92
        img_array[~mask] = ((img_array[~mask] + 0.055) / 1.055) ** 2.4
    else:
        mask = img_array <= 0.0031308
        img_array[mask] *= 12.92
        img_array[~mask] = 1.055 * (img_array[~mask] ** (1/2.4)) - 0.055
        
    return img_array

# ==========================================
# LOGIKA UTAMA (SIMULASI & DALTONISASI)
# ==========================================

def simulate_view(img_array, type='protan'):
    linear_img = gamma_correction(img_array.copy(), decode=True)
    
    lms_img = apply_matrix(linear_img, m_rgb_to_lms)
    
    if type == 'protan':
        sim_lms = apply_matrix(lms_img, m_sim_protan)
    else: 
        sim_lms = apply_matrix(lms_img, m_sim_deutan)
    
    sim_rgb = apply_matrix(sim_lms, m_lms_to_rgb)
    
    sim_rgb = np.clip(sim_rgb, 0, 1)
    return gamma_correction(sim_rgb, decode=False)

def daltonize(original_img, type='protan'):
    simulated_img = simulate_view(original_img, type)
    
    error_vector = original_img - simulated_img
    
    correction = apply_matrix(error_vector, m_error_shift)
    
    final_img = original_img + correction
    
    return np.clip(final_img, 0, 1)

# ==========================================
# EKSEKUSI PROGRAM
# ==========================================

if __name__ == "__main__":
    filename = 'test.jpg' 
    
    print("Memproses citra...")
    original = preprocess_image(filename)
    
    if original is not None:
        simulated_view = simulate_view(original, type='protan')
        daltonized_result = daltonize(original, type='protan')
        
        daltonized_simulation = simulate_view(daltonized_result, type='protan')

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0,0].imshow(original)
        axes[0,0].set_title("1. Citra Asli (Normal Vision)")
        axes[0,0].axis('off')
        
        axes[0,1].imshow(simulated_view)
        axes[0,1].set_title("2. Simulasi Protanopia (Sebelum Koreksi)")
        axes[0,1].axis('off')
        
        axes[1,0].imshow(daltonized_result)
        axes[1,0].set_title("3. Hasil Daltonisasi (Untuk Normal)")
        axes[1,0].axis('off')
        
        axes[1,1].imshow(daltonized_simulation)
        axes[1,1].set_title("4. Pandangan Protanopia terhadap Hasil Daltonisasi")
        axes[1,1].axis('off')
        
        plt.tight_layout()
        plt.show()