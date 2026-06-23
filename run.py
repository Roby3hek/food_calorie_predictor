import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from app.predict import FoodPredictor

class FoodApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🍽️ Анализатор питания")
        self.root.geometry("700x600")
        
        self.image_path = None
        self.predictor = None
        
        # Заголовок
        tk.Label(root, text="🍽️ Анализатор калорий и БЖУ", 
                font=("Arial", 18, "bold")).pack(pady=10)
        
        # Кнопки
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="📁 Загрузить фото", command=self.load_image,
                 font=("Arial", 12), width=15).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="🔍 Анализировать", command=self.predict,
                 font=("Arial", 12), width=15).pack(side=tk.LEFT, padx=5)
        
        # Изображение
        self.image_label = tk.Label(root, text="Загрузите изображение", 
                                   bg='white', width=50, height=15, relief=tk.RAISED)
        self.image_label.pack(pady=10)
        
        # Вес
        weight_frame = tk.Frame(root)
        weight_frame.pack(pady=5)
        tk.Label(weight_frame, text="Вес блюда (г):", font=("Arial", 12)).pack(side=tk.LEFT)
        self.weight_entry = tk.Entry(weight_frame, width=10, font=("Arial", 12))
        self.weight_entry.insert(0, "200")
        self.weight_entry.pack(side=tk.LEFT, padx=5)
        
        # Результаты
        self.result_text = tk.Text(root, height=10, width=60, font=("Courier", 11))
        self.result_text.pack(pady=10)
        self.result_text.insert('1.0', "Ожидание анализа...")
        self.result_text.config(state=tk.DISABLED)
        
        # Загружаем модель
        try:
            if os.path.exists('models/best_model.pth'):
                self.predictor = FoodPredictor()
                self.result_text.config(state=tk.NORMAL)
                self.result_text.delete('1.0', tk.END)
                self.result_text.insert('1.0', "✅ Модель загружена! Загрузите фото.")
                self.result_text.config(state=tk.DISABLED)
        except:
            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete('1.0', tk.END)
            self.result_text.insert('1.0', "⚠️ Модель не найдена. Обучите модель сначала.")
            self.result_text.config(state=tk.DISABLED)
    
    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if file_path:
            self.image_path = file_path
            img = Image.open(file_path)
            img.thumbnail((300, 300))
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo)
            self.image_label.image = photo
    
    def predict(self):
        if not self.predictor:
            messagebox.showerror("Ошибка", "Модель не загружена!")
            return
        if not self.image_path:
            messagebox.showerror("Ошибка", "Загрузите изображение!")
            return
        
        try:
            weight = float(self.weight_entry.get())
            result = self.predictor.predict(self.image_path, weight)
            
            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete('1.0', tk.END)
            text = f"📊 РЕЗУЛЬТАТЫ АНАЛИЗА\n"
            text += f"{'='*40}\n"
            text += f"🔥 Калории: {result['calories']:.1f} ккал\n"
            text += f"🥩 Белки:   {result['protein']:.1f} г\n"
            text += f"🧈 Жиры:    {result['fat']:.1f} г\n"
            text += f"🍚 Углеводы:{result['carbs']:.1f} г\n"
            self.result_text.insert('1.0', text)
            self.result_text.config(state=tk.DISABLED)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

if __name__ == "__main__":
    root = tk.Tk()
    app = FoodApp(root)
    root.mainloop()