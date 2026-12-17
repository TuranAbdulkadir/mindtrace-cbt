import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        paper: "#F7F5F0",
        stonecard: "#EFECE4",
        ink: "#1E293B",
        muted: "#57534E",
        tealclin: "#1F6E65",
        terra: "#B85D3B",
      },
    },
  },
  plugins: [],
};

export default config;
