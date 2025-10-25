import './styles.css';
import type { ReactNode } from 'react';

export const metadata = {
  title: 'Fashion UGC Enhancer',
  description: 'Améliorez vos images et générez une vidéo UGC mode.'
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="fr">
      <body>
        <header className="header">
          <div className="container">
            <h1 className="brand">Fashion UGC Enhancer</h1>
          </div>
        </header>
        <main className="container">
          {children}
        </main>
        <footer className="footer">
          <div className="container">© {new Date().getFullYear()} UGC Demo</div>
        </footer>
      </body>
    </html>
  );
}
