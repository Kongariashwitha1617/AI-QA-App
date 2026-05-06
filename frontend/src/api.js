/**
 * api.js — small Axios wrapper for talking to the FastAPI backend.
 *
 * What: centralizes the base URL and attaches the JWT on each request.
 * Why: repeating headers in every component is error-prone for beginners.
 */
import axios from "axios";

// Vite replaces this at build time (see README / Docker build args).
export const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export function getToken() {
  return window.localStorage.getItem("token") || "";
}

export function setToken(token) {
  window.localStorage.setItem("token", token);
}

export function clearToken() {
  window.localStorage.removeItem("token");
}

export const api = axios.create({
  baseURL: API_BASE_URL,
});

api.interceptors.request.use((config) => {
  try {
    const token = getToken();
    if (token) {
      // Bearer tokens are the standard pattern for JWT APIs.
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  } catch (err) {
    return Promise.reject(err);
  }
});
