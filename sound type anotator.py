import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import pygame
pygame.mixer.init()


# --- Gestion des fichiers ---
def scan_folder(folder):
    """
    Scanne le dossier et sous-dossiers pour trouver les entités complètes
    et signale les fichiers manquants.
    Retourne un dictionnaire {chemin_sous_dossier: [listes_entités]}
    """
    entities = {}
    for root, dirs, files in os.walk(folder):
        txt_files = [f for f in files if f.endswith('.txt')]
        png_files = [f for f in files if f.endswith('.png')]
        wav_files = [f for f in files if f.endswith('.wav')]

        names = set(os.path.splitext(f)[0] for f in txt_files + png_files + wav_files)
        folder_entities = []

        for name in names:
            missing = []
            if f"{name}.txt" not in txt_files:
                missing.append("txt")
            if f"{name}.png" not in png_files:
                missing.append("png")
            if f"{name}.wav" not in wav_files:
                missing.append("wav")
            if missing:
                print(f"Dans {root}: fichiers manquants pour '{name}': {', '.join(missing)}")
            else:
                folder_entities.append(name)

        if folder_entities:
            entities[root] = folder_entities
    return entities

# --- Lecture et écriture des fichiers txt ---
def read_txt(file_path):
    data = {}
    with open(file_path, 'r') as f:
        for line in f:
            if ':' in line:
                key, value = line.strip().split(':', 1)
                data[key.strip()] = value.strip()
    return data

def write_txt(file_path, data):
    with open(file_path, 'w') as f:
        for k, v in data.items():
            f.write(f"{k}: {v}\n")

# --- Interface graphique ---
class AnnotatorApp:
    def __init__(self, master, entities_dict):
        self.master = master
        self.entities_dict = entities_dict
        self.folder_paths = list(entities_dict.keys())
        self.current_folder = self.folder_paths[0]
        self.entities = entities_dict[self.current_folder]
        self.index = 0
        self.mode = "Sound type"  # par défaut

        self.master.title("Annotation sonore")
        self.create_main_menu()

    # --- Fenêtre principale ---
    def create_main_menu(self):
        self.clear_window()
        total_entities = sum(len(e) for e in self.entities_dict.values())
        tk.Label(self.master, text=f"Nombre total d'entités: {total_entities}").pack(pady=10)

        for folder, ent_list in self.entities_dict.items():
            tk.Label(self.master, text=f"{folder}: {len(ent_list)} entités").pack()

        # Choix mode
        mode_frame = tk.Frame(self.master)
        mode_frame.pack(pady=5)
        tk.Label(mode_frame, text="Mode d'annotation:").pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value="Sound type")
        mode_menu = ttk.Combobox(mode_frame, textvariable=self.mode_var, 
                                 values=["Sound type", "Vocalization class"], state="readonly")
        mode_menu.pack(side=tk.LEFT)

        tk.Button(self.master, text="Lancer l'annotation", command=self.start_annotation).pack(pady=10)
        tk.Button(self.master, text="Quitter", command=self.master.quit).pack()

    def start_annotation(self):
        self.mode = self.mode_var.get()
        self.show_entity()

    # --- Affichage d'une entité ---
    def show_entity(self):
        self.clear_window()

        # Sélecteur de dossier et entité
        folder_frame = tk.Frame(self.master)
        folder_frame.pack(pady=5)

        tk.Label(folder_frame, text="Dossier:").pack(side=tk.LEFT)
        self.folder_var = tk.StringVar(value=self.current_folder)
        folder_menu = ttk.Combobox(folder_frame, textvariable=self.folder_var, values=self.folder_paths, state="readonly")
        folder_menu.pack(side=tk.LEFT)
        folder_menu.bind("<<ComboboxSelected>>", self.change_folder)

        tk.Label(folder_frame, text="Entité:").pack(side=tk.LEFT, padx=(10,0))
        self.entity_var = tk.StringVar(value=self.entities[self.index])
        self.entity_menu = ttk.Combobox(folder_frame, textvariable=self.entity_var, values=self.entities, state="readonly")
        self.entity_menu.pack(side=tk.LEFT)
        self.entity_menu.bind("<<ComboboxSelected>>", self.change_entity)

        # --- Frame horizontal texte + image ---
        main_frame = tk.Frame(self.master)
        main_frame.pack(pady=10)

        # Texte à gauche
        self.txt_path = os.path.join(self.current_folder, self.entities[self.index] + ".txt")
        self.txt_data = read_txt(self.txt_path)
        self.text_frame = tk.Frame(main_frame)
        self.text_frame.grid(row=0, column=0, sticky='nw', padx=10)
        for k, v in self.txt_data.items():
            tk.Label(self.text_frame, text=f"{k}: {v}", anchor='w').pack(anchor='w')

        # Image à droite
        img_path = os.path.join(self.current_folder, self.entities[self.index] + ".png")
        image = Image.open(img_path)
        image = image.resize((1211, 600))  # Ajuste la taille de l'image
        self.photo = ImageTk.PhotoImage(image)
        self.img_label = tk.Label(main_frame, image=self.photo)
        self.img_label.grid(row=0, column=1)

        # Audio
        wav_path = os.path.join(self.current_folder, self.entities[self.index] + ".wav")
        tk.Button(self.master, text="Play Audio", command=lambda: self.play_audio(wav_path)).pack(pady=5)

        # --- Compteur entité ---
        self.counter_label = tk.Label(self.master, text=f"{self.index + 1} / {len(self.entities)}", anchor='w')
        self.counter_label.pack(side=tk.LEFT, padx=10, pady=5)

        # Navigation
        nav_frame = tk.Frame(self.master)
        nav_frame.pack(pady=5)
        if self.index > 0:
            tk.Button(nav_frame, text="← Précédent", command=self.prev_entity).pack(side=tk.LEFT, padx=5)
        if self.index < len(self.entities)-1:
            tk.Button(nav_frame, text="Suivant →", command=self.next_entity).pack(side=tk.LEFT, padx=5)

        # Annotation
        ann_frame = tk.Frame(self.master)
        ann_frame.pack(pady=10)

        if self.mode == "Sound type":
            # Organisation boutons en 3 lignes
            buttons_grid = [
                ["Stationary", "Impulse", "Harmonic"],
                ["Impulse & Harmonic", "Stationary & Impulse", "Stationary & Harmonic"],
                ["Stationary & Impulse & Harmonic", "Other"]
            ]
            for r, row in enumerate(buttons_grid):
                for c, b in enumerate(row):
                    tk.Button(ann_frame, text=b, width=20, command=lambda b=b: self.annotate(b)).grid(row=r, column=c, padx=5, pady=5)
        else:
            # Saisie manuelle pour Vocalization class
            tk.Label(ann_frame, text="Vocalization class:").pack(side=tk.LEFT)
            self.vocal_entry = tk.Entry(ann_frame)
            self.vocal_entry.pack(side=tk.LEFT, padx=5)
            tk.Button(ann_frame, text="Valider", command=self.validate_vocal).pack(side=tk.LEFT, padx=5)

    def clear_window(self):
        for widget in self.master.winfo_children():
            widget.destroy()

    # --- Lecture audio ---
    def play_audio(self, path):
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()

    # --- Annotation ---
    def annotate(self, annotation):
        self.txt_data["Sound type"] = annotation
        write_txt(self.txt_path, self.txt_data)
        self.next_after_annotation()

    def validate_vocal(self):
        val = self.vocal_entry.get().strip()
        if not val:
            messagebox.showwarning("Attention", "Veuillez entrer une valeur.")
            return
        self.txt_data["Vocalization class"] = val
        write_txt(self.txt_path, self.txt_data)
        self.next_after_annotation()

    def next_after_annotation(self):
        if self.index < len(self.entities)-1:
            self.index += 1
            self.show_entity()
        else:
            messagebox.showinfo("Info", "Annotation terminée pour ce dossier.")

    # --- Navigation ---
    def prev_entity(self):
        if self.index > 0:
            self.index -= 1
            self.show_entity()

    def next_entity(self):
        if self.index < len(self.entities)-1:
            self.index += 1
            self.show_entity()

    def change_folder(self, event):
        self.current_folder = self.folder_var.get()
        self.entities = self.entities_dict[self.current_folder]
        self.index = 0
        self.show_entity()

    def change_entity(self, event):
        self.index = self.entities.index(self.entity_var.get())
        self.show_entity()


# --- Programme principal ---
if __name__ == "__main__":
    root = tk.Tk()
    folder_selected = filedialog.askdirectory(title="Sélectionner le dossier contenant les fichiers")
    if folder_selected:
        entities_dict = scan_folder(folder_selected)
        if not entities_dict:
            messagebox.showerror("Erreur", "Aucune entité complète trouvée.")
        else:
            app = AnnotatorApp(root, entities_dict)
            root.mainloop()
