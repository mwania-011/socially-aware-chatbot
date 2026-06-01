import json
from pathlib import Path
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt')

MAX_MSG_LEN = 200  

class BehavioralDataset:
    def __init__(self, data_dir="data/behavioral", seq_len=20):
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.conversations = []
        self.tokenized_sequences = []
        self.vocab = {}
        self.load_data()
        self.build_vocab()
        self.tokenize_sequences()

    def load_data(self):
        # Load Cornell Movie Dialogs
        movie_lines = self.data_dir / "movie_lines.txt"
        movie_conversations = self.data_dir / "movie_conversations.txt"

        lines = {}
        if movie_lines.exists():
            with open(movie_lines, encoding='utf-8', errors='ignore') as f:
                for line in f:
                    parts = line.strip().split(" +++$+++ ")
                    if len(parts) == 5:
                        line_id, _, _, _, text = parts
                        lines[line_id] = text

        if movie_conversations.exists():
            with open(movie_conversations, encoding='utf-8', errors='ignore') as f:
                for line in f:
                    parts = line.strip().split(" +++$+++ ")
                    if len(parts) == 4:
                        convo_ids = eval(parts[3])
                        convo_text = [lines[i] for i in convo_ids if i in lines]
                        if convo_text:
                            self.conversations.append(convo_text)

        # Load Persona-Chat safely
        personachat_file = self.data_dir / "personachat_self_original.json"
        if personachat_file.exists():
            with open(personachat_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for convo in data.get('train', []):
                    messages = []
                    # Try common keys
                    if 'dialog' in convo:
                        messages = [msg['utterance'] for msg in convo['dialog']]
                    elif 'utterances' in convo:  # alternate structure
                        for utt in convo['utterances']:
                            history = utt.get('history', [])
                            messages.extend(history)
                            candidates = utt.get('candidates', [])
                            if candidates:
                                messages.append(candidates[0])
                    if messages:
                        self.conversations.append(messages)

    def build_vocab(self):
        all_tokens = set()
        for convo in self.conversations:
            for msg in convo:
                # truncate long messages
                tokens = word_tokenize(msg.lower())[:MAX_MSG_LEN]
                all_tokens.update(tokens)
        self.vocab = {word: idx+4 for idx, word in enumerate(sorted(all_tokens))}
        # Add special tokens
        self.vocab['<pad>'] = 0
        self.vocab['<unk>'] = 1
        self.vocab['<start>'] = 2
        self.vocab['<end>'] = 3
        self.inv_vocab = {v:k for k,v in self.vocab.items()}

    def tokenize_sequences(self):
        for convo in self.conversations:
            for msg in convo:
                tokens = word_tokenize(msg.lower())[:MAX_MSG_LEN]  # truncate
                token_ids = [self.vocab.get(tok, self.vocab['<unk>']) for tok in tokens]
                if len(token_ids) >= self.seq_len:
                    # sliding window
                    for i in range(len(token_ids) - self.seq_len):
                        self.tokenized_sequences.append(token_ids[i:i+self.seq_len])

    def get_vocab_size(self):
        return len(self.vocab)

    def get_sequences(self):
        return self.tokenized_sequences
