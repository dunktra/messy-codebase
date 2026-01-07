/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'voice-primary': '#3b82f6',
        'voice-secondary': '#8b5cf6',
        'voice-accent': '#10b981',
        'voice-warning': '#f59e0b',
        'voice-danger': '#ef4444',
      }
    },
  },
  plugins: [],
}
