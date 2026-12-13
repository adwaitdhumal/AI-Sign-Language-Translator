export interface SignPrediction {
  label: string;
  confidence: number;
  is_confident: boolean;
  top_probabilities: Record<string, number>;
  unconfident_reason?: string | null;
}

export interface RecognitionResultMessage {
  type: "recognition_result";
  seq: number;
  client_sent_at_ms: number;
  server_received_at_ms: number;
  server_processed_at_ms: number;
  processing_ms: number;
  predictions: SignPrediction[];
  primary_prediction?: SignPrediction | null;
  is_confident: boolean;
}

export interface RecognitionErrorMessage {
  type: "error";
  seq?: number;
  message: string;
}
