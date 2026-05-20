import { useState } from "react";

export default function UploadBox({ onAnalyze, loading }) {
  const [selectedFile, setSelectedFile] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];

    if (file) {
      setSelectedFile(file);
    }
  };

  const handleAnalyze = () => {
    if (!selectedFile) {
      alert("Please select a video first");
      return;
    }

    onAnalyze(selectedFile);
  };

  return (
    <div className="upload-box">
      <input
        type="file"
        accept="video/*"
        onChange={handleFileChange}
      />

      <button
        type="button"
        onClick={handleAnalyze}
        disabled={loading}
      >
        {loading ? "Analyzing..." : "Analyze Video"}
      </button>
    </div>
  );
}