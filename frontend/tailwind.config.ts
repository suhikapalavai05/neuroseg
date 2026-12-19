import type { Config } from "tailwindcss";

// Tokens: a cool radiology-film shell; dark slate only where images are read.
const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        film: { DEFAULT: "#E8EDF1", raised: "#F4F7F9", deep: "#DCE3E9" },
        ink: "#15212C",
        graphite: "#53626F",
        rule: "#C5CFD8",
        cobalt: { DEFAULT: "#2347C6", hover: "#1B399F", soft: "#DCE4FA" },
        lightbox: { DEFAULT: "#0E1A24", raised: "#172633", rule: "#2A3B4A", text: "#D5DFE7" },
        expert: "#2FBF84",
        model: "#E5426F",
        caution: "#9A5B00",
      },
      fontFamily: {
        sans: ['"Archivo Variable"', "Archivo", "system-ui", "sans-serif"],
      },
      fontSize: {
        // modular scale ≈ 1.25 on a 16px base
        xs: ["0.8rem", { lineHeight: "1.4" }],
        sm: ["0.9rem", { lineHeight: "1.5" }],
        base: ["1rem", { lineHeight: "1.6" }],
        lg: ["1.25rem", { lineHeight: "1.5" }],
        xl: ["1.563rem", { lineHeight: "1.3" }],
        "2xl": ["1.953rem", { lineHeight: "1.2" }],
        "3xl": ["2.441rem", { lineHeight: "1.1" }],
        "4xl": ["3.052rem", { lineHeight: "1.02" }],
      },
      maxWidth: { prose: "68ch" },
      keyframes: {
        scan: { "0%": { transform: "translateY(-100%)" }, "100%": { transform: "translateY(100%)" } },
      },
      animation: { scan: "scan 1.6s ease-in-out infinite" },
    },
  },
  plugins: [],
};
export default config;
