from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sequence_model import SequencePredictor, process_json_in_chunks


def evaluate_model(model, test_sessions):
    """Evaluate the model on test sessions and return accuracy, precision, recall, and F1-score."""
    model.model.eval()  # Set the model to evaluation mode
    predictions = []
    actuals = []

    for session in test_sessions:
        events = [event['event_n'] for event in session.get('list_of_events', [])]
        if len(events) >= model.seq_length:
            for i in range(len(events) - model.seq_length):
                input_seq = events[i:i + model.seq_length]
                actual_next_event = events[i + model.seq_length]
                predicted_probs = model.predict_proba(input_seq)
                
                # Get the event with the highest probability as the prediction
                predicted_event = max(predicted_probs, key=predicted_probs.get)
                
                predictions.append(predicted_event)
                actuals.append(actual_next_event)

    # Calculate metrics
    accuracy = accuracy_score(actuals, predictions)
    precision = precision_score(actuals, predictions, average='weighted', zero_division=0)
    recall = recall_score(actuals, predictions, average='weighted', zero_division=0)
    f1 = f1_score(actuals, predictions, average='weighted', zero_division=0)

    return accuracy, precision, recall, f1


def train_and_evaluate(json_file: str):
    """Train and evaluate stats"""
    model = SequencePredictor(seq_length=5, batch_size=64)
    
    print("Loading sessions...")
    all_sessions = []
    for chunk in process_json_in_chunks(json_file):
        all_sessions.extend(chunk)
    
    if len(all_sessions) == 0:
        raise ValueError("No valid sessions found in the data")
    
    # Split data into training and testing
    train_size = int(0.8 * len(all_sessions))
    train_sessions = all_sessions[:train_size]
    test_sessions = all_sessions[train_size:]

    # Train model
    print(f"Training model on {len(train_sessions)} sessions...")
    model.fit(train_sessions, epochs=10)
    
    # Evaluate model
    accuracy, precision, recall, f1 = evaluate_model(model, test_sessions)
    print(f"Model Accuracy: {accuracy:.2%}")
    print(f"Model Precision: {precision:.2%}")
    print(f"Model Recall: {recall:.2%}")
    print(f"Model F1 Score: {f1:.2%}")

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
    
    except Exception as e:
        print(f"Error: {str(e)}")
