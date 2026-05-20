import React, { useState } from 'react';
import axios from 'axios';

const Home = () => {
    const [file, setFile] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);

    const handleFileChange = (e) => {
        setFile(e.target.files[0]);
    };

    const analyzeVideo = async () => {
        if (!file) return alert("Please select a video file first!");
        
        setLoading(true);
        const formData = new FormData();
        formData.append('file', file);

        try {
            // Adjust the URL if your Flask backend uses a different port
            const response = await axios.post('http://localhost:5000/api/detection/analyze', formData, {
                headers: { 'Content-Type': 'multipart/form-data' }
            });
            setResult(response.data);
        } catch (error) {
            console.error("Error analyzing video:", error);
            alert("Failed to analyze video. Check the backend logs.");
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="home-container" style={{ padding: '20px', color: 'white', backgroundColor: '#1a1a2e' }}>
            <h1>DeepFake Detection System</h1>
            
            <input type="file" onChange={handleFileChange} />
            <button onClick={analyzeVideo} disabled={loading}>
                {loading ? "Analyzing..." : "Analyze Video"}
            </button>

            {result && !result.error && (
                <div className="analysis-results" style={{ marginTop: '20px' }}>
                    <h2>Analysis Result</h2>
                    <p>Prediction: <strong>{result.prediction}</strong></p>
                    <p>Confidence: {(result.confidence * 100).toFixed(2)}%</p>
                    <p>Fake Probability: {(result.fake_probability * 100).toFixed(2)}%</p>
                    <p>Real Probability: {(result.real_probability * 100).toFixed(2)}%</p>
                    <p>Frames Analyzed: {result.frames_analyzed}</p>
                    <p>Processing Time: {result.processing_time}</p>
                </div>
            )}
            
            {result && result.error && <p style={{ color: 'red' }}>Error: {result.error}</p>}
        </div>
    );
};

export default Home;