"""
Prediction model for event sequences.
Uses LSTM (Long Short-Term Memory) to learn patterns in event sequences.
Includes sequence padding, embedding layer, and probability-based predictions.
Focuses on most common 10 patterns and shows predictions for them.
"""
import json
import numpy 
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from typing import List, Dict
from tqdm import tqdm

class EventSequenceDataset(Dataset):
    """Dataset class for event sequences
    
    Handles sequence padding and conversion to tensors for PyTorch
    """
    def __init__(self, sequences, vocab, seq_length=5):
        self.sequences = sequences
        self.vocab = vocab
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if len(seq) < self.seq_length + 1:
            # Pad sequence if too short
            seq = ['<PAD>'] * (self.seq_length + 1 - len(seq)) + seq
        
        # Convert events to indices
        indices = [self.vocab.get(event, self.vocab['<UNK>']) for event in seq]
        
        # Input sequence and target
        x = torch.tensor(indices[:-1], dtype=torch.long)
        y = torch.tensor(indices[-1], dtype=torch.long)
        
        return x, y

class LSTMPredictor(nn.Module):
    """LSTM-based sequence prediction model
    
    Architecture:
    1. Embedding layer
    2. LSTM layers
    3. Dropout for regularization
    4. Final linear layer
    """
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        out = self.dropout(lstm_out)
        out = self.fc(out[:, -1, :])  # Take only the last output
        return out

class SequencePredictor:
    """Main class for sequence prediction
    
    Features:
    - Vocabulary building with frequency threshold
    - Sequence preparation with padding
    - LSTM-based training
    - Probability-based predictions
    """

    def __init__(self, seq_length=5, batch_size=64):
        self.seq_length = seq_length
        self.batch_size = batch_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.vocab = None
        self.reverse_vocab = None
        self.model = None
        # Store sequence frequencies
        self.sequence_counter = Counter()
        
    def _build_vocabulary(self, sessions):
        """Build vocabulary from sessions with frequency threshold"""
        # Count all events
        event_counts = Counter()
        for session in sessions:
            events = [event['event_n'] for event in session.get('list_of_events', [])]
            event_counts.update(events)
        
        # Create vocabulary with special tokens
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        for event, count in event_counts.most_common():
            if count >= 5:  # Min frequency threshold
                self.vocab[event] = len(self.vocab)
        
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        return self.vocab
    
    def _prepare_sequences(self, sessions):
        """Prepare sequences from sessions and count their frequencies"""
        sequences = []
        for session in sessions:
            events = [event['event_n'] for event in session.get('list_of_events', [])]
            if len(events) >= 2:  # Need at least 2 events
                # Create overlapping sequences and count them
                for i in range(len(events) - self.seq_length):
                    seq = tuple(events[i:i + self.seq_length + 1])
                    sequences.append(list(seq))
                    self.sequence_counter[seq] += 1
        return sequences
    
    def get_common_sequences(self, n=10):
        """Get n most common sequences with their frequencies"""
        return self.sequence_counter.most_common(n)
    
    def fit(self, sessions, epochs=10, learning_rate=0.001):
        """Train the model on sessions data"""
        print("Building vocabulary...")
        self._build_vocabulary(sessions)
        
        print("Preparing sequences...")
        sequences = self._prepare_sequences(sessions)
        
        # Create dataset and dataloader
        dataset = EventSequenceDataset(sequences, self.vocab, self.seq_length)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Initialize model
        self.model = LSTMPredictor(len(self.vocab)).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        print(f"Training on {len(sequences)} sequences...")
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            
            for batch_x, batch_y in progress_bar:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(batch_x)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': total_loss/(progress_bar.n+1)})
            
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
    
    def predict_proba(self, current_events: List[str], top_k=3) -> Dict[str, float]:
        """Predict next event probabilities for a sequence of events"""
        if not self.model:
            return {}
        
        # Convert events to indices
        event_indices = []
        for event in current_events[-self.seq_length:]:
            idx = self.vocab.get(event, self.vocab['<UNK>'])
            event_indices.append(idx)
        
        # Pad if necessary
        if len(event_indices) < self.seq_length:
            event_indices = [self.vocab['<PAD>']] * (self.seq_length - len(event_indices)) + event_indices
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor([event_indices], dtype=torch.long).to(self.device)
            output = self.model(x)
            probs = torch.softmax(output, dim=1)
            
            # Get top-k predictions
            top_probs, top_indices = torch.topk(probs[0], k=min(top_k, len(self.vocab)))
            
            predictions = {}
            for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
                event = self.reverse_vocab[idx]
                if event not in ['<PAD>', '<UNK>']:
                    predictions[event] = float(prob)
            
            return predictions

def process_json_in_chunks(file_path: str, chunk_size: int = 1000):
    """Process JSON file in chunks to save memory"""
    chunk = []
    with open(file_path, 'r') as file:
        for line in file:
            try:
                session = json.loads(line.strip())
                chunk.append(session)
                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []
            except json.JSONDecodeError:
                continue
        if chunk:
            yield chunk

def train_and_evaluate(json_file: str):
    """Train and evaluate stats"""
    # Initialize model with sequence length 5
    model = SequencePredictor(seq_length=5, batch_size=64)
    
    print("Loading sessions...")
    all_sessions = []
    for chunk in process_json_in_chunks(json_file):
        all_sessions.extend(chunk)
    
    if len(all_sessions) == 0:
        raise ValueError("No valid sessions found in the data")
    
    # Train model
    print(f"Training model on {len(all_sessions)} sessions...")
    model.fit(all_sessions, epochs=10)
    
    # Get model statistics
    stats = {
        'vocab_size': len(model.vocab),
        'total_sessions': len(all_sessions)
    }
    
    return model, stats

if __name__ == "__main__":
    json_file = "seco_logs_events_anonymized.json"
    
    try:
        model, stats = train_and_evaluate(json_file)
        
        print("\nModel Statistics:")
        print(f"Vocabulary Size: {stats['vocab_size']}")
        print(f"Total Sessions: {stats['total_sessions']}")
        
        # Show most common sequences and their predictions
        print("\nMost Common Event Sequences:")
        common_sequences = model.get_common_sequences(10)
        
        for sequence, freq in common_sequences:
            print(f"\nSequence (occurs {freq} times):")
            print(" -> ".join(sequence[:-1]))  # Show all but last event
            print("Actual next event:", sequence[-1])
            
            # Get model predictions
            probs = model.predict_proba(list(sequence[:-1]))
            print("Model's top 3 predictions:")
            for next_event, prob in probs.items():
                print(f"  - '{next_event}': {prob:.2%}")
                
    except Exception as e:
        print(f"Error: {str(e)}")
