import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth

def find_template(main_image_path, template_path, threshold=0.8, output_path='result.jpg'):

    main_img = cv2.imread(main_image_path)
    template = cv2.imread(template_path)
    
    if main_img is None or template is None:
        raise ValueError("Не удалось загрузить изображения")
    
    result = cv2.matchTemplate(main_img, template, cv2.TM_CCOEFF_NORMED)
    locations = np.where(result >= threshold)
    
    points = np.array([[x, y] for x, y in zip(*locations[::-1])])
    
    cluster_centers = []
    if len(points) > 0:

        bandwidth = estimate_bandwidth(points, quantile=0.2)
        
        if bandwidth <= 0:
            bandwidth = 50 

        ms = MeanShift(bandwidth=bandwidth)
        ms.fit(points)
        cluster_centers = ms.cluster_centers_
    
    main_img_rgb = cv2.cvtColor(main_img, cv2.COLOR_BGR2RGB)
    result_img = main_img_rgb.copy()  # Копия для рисования прямоугольников
    h, w = template.shape[:2]
    
    for center in cluster_centers:
        x, y = int(center[0]), int(center[1])
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 3)

        cv2.putText(result_img, f'({x},{y})', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    template_rgb = cv2.cvtColor(template, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(template_rgb)
    plt.title(f'Шаблон для поиска\nРазмер: {w}x{h}')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(result_img)
    plt.title(f'Найдено шаблонов: {len(cluster_centers)}')
    plt.axis('off')
    
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Результат сохранен в файл: {output_path}")
    
    plt.show()
    
    return cluster_centers

if __name__ == "__main__":

    centers = find_template('Image.jpg', 'template.jpg', 0.8, 'result.jpg')
    print(f"Найдено шаблонов: {len(centers)}")
    for i, center in enumerate(centers):
        print(f"Шаблон {i+1}: координаты ({int(center[0])}, {int(center[1])})")