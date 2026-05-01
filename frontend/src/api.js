import axios from "axios";

const api = axios.create({
  baseURL: "http://localhost:8000",
});

export async function analyzeResume(file, targetRole) {
  const formData = new FormData();
  formData.append("resume", file);
  formData.append("target_role", targetRole);

  const response = await api.post("/analyze-resume", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });

  return response.data;
}
