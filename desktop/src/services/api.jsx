import axios from "axios";

const API = axios.create({
  baseURL: "http://localhost:5000/api",
});

export const analyzeVideo = async (file) => {
  const formData = new FormData();
  formData.append("file", file);

  const response = await API.post(
    "/detection/analyze",
    formData,
    {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    }
  );

  return response.data;
};