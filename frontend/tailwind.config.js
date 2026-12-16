/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
      },
      colors: {
        ink: '#17223b',
        muted: '#6d7890',
        brand: '#4356d8',
      },
      boxShadow: {
        card: '0 18px 50px rgba(29, 42, 82, 0.08)',
      },
    },
  },
  plugins: [],
}
