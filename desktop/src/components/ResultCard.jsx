export default function ResultCard({ result }) {
  if (!result) return null;

  return (
    <div className="result-card">
      <h2>Analysis Result</h2>

      <p>
        <strong>Prediction:</strong> {result.prediction}
      </p>

      <p>
        <strong>Confidence:</strong>{" "}
        {(result.confidence * 100).toFixed(2)}%
      </p>

      <p>
        <strong>Fake Probability:</strong>{" "}
        {(result.fake_probability * 100).toFixed(2)}%
      </p>

      <p>
        <strong>Real Probability:</strong>{" "}
        {(result.real_probability * 100).toFixed(2)}%
      </p>

      <p>
        <strong>Frames Analyzed:</strong>{" "}
        {result.frames_analyzed}
      </p>

      <p>
        <strong>Processing Time:</strong>{" "}
        {result.processing_time_ms} ms
      </p>

      {result.artifacts && result.artifacts.length > 0 && (
        <div>
          <h3>Detected Artifacts</h3>

          <ul>
            {result.artifacts.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}