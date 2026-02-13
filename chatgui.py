import os
import json
import pickle
import random
import nltk
import numpy as np
import tkinter as tk
from tkinter import Scrollbar, Text, Button, END, NORMAL, DISABLED
from nltk.stem import WordNetLemmatizer
from keras.models import load_model

# Environment fix for Keras 3
os.environ["TF_USE_LEGACY_KERAS"] = "1"

class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("EQ-REV Intelligence Bot")
        self.root.geometry("420x550")
        self.root.resizable(width=False, height=False)
        self.root.configure(bg="#2C3E50")

        # Load Brain
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.model = load_model('chatbot_model.keras')
            self.intents = json.loads(open('intents.json').read())
            self.words = pickle.load(open('words.pkl', 'rb'))
            self.classes = pickle.load(open('classes.pkl', 'rb'))
        except Exception as e:
            print(f"Error loading files: {e}")

        self._setup_main_window()

    def _setup_main_window(self):
        # Chat Display Window
        self.ChatLog = Text(self.root, bd=0, bg="#ecf0f1", height="8", width="50", font="Arial 12", wrap="word")
        self.ChatLog.config(state=DISABLED)

        # Scrollbar
        self.scrollbar = Scrollbar(self.root, command=self.ChatLog.yview)
        self.ChatLog['yscrollcommand'] = self.scrollbar.set

        # Entry Box
        self.EntryBox = Text(self.root, bd=0, bg="white", width="29", height="5", font="Arial 12")
        self.EntryBox.bind("<Return>", self._on_enter_pressed) # ENTER KEY SUPPORT

        # Send Button
        self.SendButton = Button(self.root, font=("Verdana", 10, 'bold'), text="SEND", 
                                 width="10", height=5, bd=0, bg="#1ABC9C", activebackground="#16A085",
                                 fg='#ffffff', command=self.send_msg)

        # Placement
        self.ChatLog.place(x=6, y=6, height=400, width=390)
        self.scrollbar.place(x=396, y=6, height=400)
        self.EntryBox.place(x=6, y=415, height=120, width=300)
        self.SendButton.place(x=315, y=415, height=120, width=95)

    def _on_enter_pressed(self, event):
        self.send_msg()
        return "break" # Prevents newline in entry box

    def send_msg(self):
        msg = self.EntryBox.get("1.0", 'end-1c').strip()
        self.EntryBox.delete("0.0", END)

        if msg != '':
            self.append_message("You", msg, "#2980B9")
            res = self.get_bot_response(msg)
            self.append_message("Bot", res, "#2C3E50")

    def append_message(self, sender, text, color):
        self.ChatLog.config(state=NORMAL)
        self.ChatLog.insert(END, f"{sender}: ", ("bold",))
        self.ChatLog.insert(END, f"{text}\n\n")
        self.ChatLog.tag_config("bold", font=("Arial 12 bold"), foreground=color)
        self.ChatLog.config(state=DISABLED)
        self.ChatLog.yview(END)

    def get_bot_response(self, msg):
        # Pre-processing & Prediction logic remains same as your original
        p = self._bow(msg)
        res = self.model.predict(np.array([p]), verbose=0)[0]
        results = [[i, r] for i, r in enumerate(res) if r > 0.25]
        results.sort(key=lambda x: x[1], reverse=True)
        
        if results:
            tag = self.classes[results[0][0]]
            for i in self.intents['intents']:
                if i['tag'] == tag:
                    return random.choice(i['responses'])
        return "I'm not sure I understand. Can you rephrase?"

    def _bow(self, sentence):
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [self.lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        bag = [0] * len(self.words)
        for s in sentence_words:
            for i, w in enumerate(self.words):
                if w == s: bag[i] = 1
        return np.array(bag)

if __name__ == "__main__":
    root = tk.Tk()
    ChatbotGUI(root)
    root.mainloop()