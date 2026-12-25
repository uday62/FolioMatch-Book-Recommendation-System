import { useEffect, useMemo, useState } from 'react';
import { Menu, Search } from 'lucide-react';
import {
  Book,
  NavPage,
  ReadingHistoryEntry,
  ReadingStatus,
  UserPreferences,
} from './types/book';
import {
  getBookMatchScore,
  getPersonalizedRecommendations,
} from './ml/recommendationEngine';
import { Sidebar } from './components/Sidebar';
import { BookDetailModal } from './components/BookDetailModal';
import { HomeDashboard } from './pages/HomeDashboard';
import { DiscoverBooks } from './pages/DiscoverBooks';
import { PreferencesPage } from './pages/PreferencesPage';
import { RecommendedBooks } from './pages/RecommendedBooks';
import { ReadingHistoryPage } from './pages/ReadingHistoryPage';
import { AboutProjectPage } from './pages/AboutProjectPage';

const PREFS_STORAGE_KEY = 'foliomatch_preferences_v1';
const HISTORY_STORAGE_KEY = 'foliomatch_history_v1';

const DEFAULT_PREFERENCES: UserPreferences = {
  favoriteGenres: ['Science Fiction', 'Mystery & Thriller', 'Science & Nature'],
  favoriteAuthors: ['Andy Weir', 'Ursula K. Le Guin'],
  preferredLanguage: 'All',
  minRating: 3.8,
  maxRating: 5.0,
  seedBookIds: [1, 25],
};

const DEFAULT_HISTORY: ReadingHistoryEntry[] = [
  { bookId: 1, status: 'read', userRating: 5, updatedAt: '2026-12-20T10:00:00.000Z' },
  { bookId: 25, status: 'read', userRating: 5, updatedAt: '2026-12-18T10:00:00.000Z' },
  { bookId: 59, status: 'reading', userRating: 4, updatedAt: '2026-12-23T10:00:00.000Z' },
  { bookId: 13, status: 'want', updatedAt: '2026-12-24T10:00:00.000Z' },
];

function loadFromStorage<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [activePage, setActivePage] = useState<NavPage>('dashboard');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedBook, setSelectedBook] = useState<Book | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [preferences, setPreferences] = useState<UserPreferences>(() =>
    loadFromStorage(PREFS_STORAGE_KEY, DEFAULT_PREFERENCES)
  );
  const [history, setHistory] = useState<ReadingHistoryEntry[]>(() =>
    loadFromStorage(HISTORY_STORAGE_KEY, DEFAULT_HISTORY)
  );

  useEffect(() => {
    try {
      localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(preferences));
    } catch {
      // Ignore storage quota errors
    }
  }, [preferences]);

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history));
    } catch {
      // Ignore storage quota errors
    }
  }, [history]);

  const recommendations = useMemo(
    () => getPersonalizedRecommendations(preferences, history, 10, true),
    [preferences, history]
  );

  const readCount = useMemo(() => history.filter((h) => h.status === 'read').length, [history]);
  const readingCount = useMemo(() => history.filter((h) => h.status === 'reading').length, [history]);
  const wantCount = useMemo(() => history.filter((h) => h.status === 'want').length, [history]);

  const handleSetStatus = (bookId: number, status: ReadingStatus | null) => {
    setHistory((prev) => {
      if (status === null) {
        return prev.filter((item) => item.bookId !== bookId);
      }
      const existing = prev.find((item) => item.bookId === bookId);
      const now = new Date().toISOString();
      if (existing) {
        return prev.map((item) =>
          item.bookId === bookId ? { ...item, status, updatedAt: now } : item
        );
      }
      return [
        {
          bookId,
          status,
          userRating: status === 'read' ? 4 : undefined,
          updatedAt: now,
        },
        ...prev,
      ];
    });
  };

  const handleRateBook = (bookId: number, rating: number) => {
    setHistory((prev) => {
      const existing = prev.find((item) => item.bookId === bookId);
      const now = new Date().toISOString();
      if (existing) {
        return prev.map((item) =>
          item.bookId === bookId ? { ...item, userRating: rating, updatedAt: now } : item
        );
      }
      return [{ bookId, status: 'read', userRating: rating, updatedAt: now }, ...prev];
    });
  };

  const handleNavigate = (page: NavPage) => {
    setActivePage(page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleTopSearchChange = (value: string) => {
    setSearchQuery(value);
    if (value.trim() && activePage !== 'discover') {
      setActivePage('discover');
    }
  };

  const selectedBookEntry = selectedBook
    ? history.find((h) => h.bookId === selectedBook.id)
    : undefined;
  const selectedBookMatch = selectedBook
    ? getBookMatchScore(selectedBook, preferences, history)
    : undefined;

  return (
    <div className="min-h-screen bg-[#F8F9FA] text-[#111827]">
      <Sidebar
        activePage={activePage}
        onNavigate={handleNavigate}
        readCount={readCount}
        readingCount={readingCount}
        wantCount={wantCount}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex min-h-screen flex-col lg:pl-[252px]">
        {/* Clean single-row top bar with global search & 1 primary action */}
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-neutral-200 bg-white/95 px-4 backdrop-blur-xs sm:px-8">
          <div className="flex flex-1 items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-md p-2 text-[#4B5563] hover:bg-neutral-100 lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>

            <div className="relative w-full max-w-lg">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#9CA3AF]"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => handleTopSearchChange(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && searchQuery.trim()) {
                    handleNavigate('discover');
                  }
                }}
                placeholder="Search by title, author, genre, or theme..."
                aria-label="Search books"
                className="w-full rounded-md border border-neutral-200 bg-[#F8F9FA] py-2 pl-9 pr-3 text-sm text-[#111827] placeholder:text-[#9CA3AF] focus:border-[#1E3A8A] focus:bg-white focus:outline-none focus:ring-1 focus:ring-[#1E3A8A]"
              />
            </div>
          </div>

          <button
            type="button"
            onClick={() => handleNavigate('preferences')}
            className="rounded-md bg-[#1E3A8A] px-4 py-2 text-xs font-medium text-white whitespace-nowrap shrink-0 transition-colors hover:bg-[#1D4ED8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A8A] focus-visible:ring-offset-2"
          >
            Update Preferences
          </button>
        </header>

        {/* Main Content Viewport */}
        <main className="mx-auto w-full max-w-[1280px] flex-1 px-4 py-8 sm:px-8">
          {activePage === 'dashboard' && (
            <HomeDashboard
              preferences={preferences}
              history={history}
              recommendations={recommendations}
              onNavigate={handleNavigate}
              onSelectBook={setSelectedBook}
              onSetStatus={handleSetStatus}
            />
          )}

          {activePage === 'discover' && (
            <DiscoverBooks
              searchQuery={searchQuery}
              onSearchChange={setSearchQuery}
              history={history}
              onSelectBook={setSelectedBook}
              onSetStatus={handleSetStatus}
            />
          )}

          {activePage === 'preferences' && (
            <PreferencesPage
              preferences={preferences}
              onSavePreferences={setPreferences}
              onNavigate={handleNavigate}
            />
          )}

          {activePage === 'recommended' && (
            <RecommendedBooks
              preferences={preferences}
              history={history}
              onNavigate={handleNavigate}
              onSelectBook={setSelectedBook}
              onSetStatus={handleSetStatus}
            />
          )}

          {activePage === 'history' && (
            <ReadingHistoryPage
              history={history}
              onSelectBook={setSelectedBook}
              onSetStatus={handleSetStatus}
              onRateBook={handleRateBook}
              onNavigate={handleNavigate}
            />
          )}

          {activePage === 'about' && <AboutProjectPage />}
        </main>

        <footer className="border-t border-neutral-200 bg-white px-4 py-5 text-xs text-[#6B7280] sm:px-8">
          <div className="mx-auto flex max-w-[1280px] flex-col items-start justify-between gap-2 sm:flex-row sm:items-center">
            <p>FolioMatch — Content-Based Book Recommendation System</p>
            <button
              type="button"
              onClick={() => handleNavigate('about')}
              className="text-[#1E3A8A] hover:underline whitespace-nowrap"
            >
              Download Python &amp; Streamlit Source Code
            </button>
          </div>
        </footer>
      </div>

      <BookDetailModal
        book={selectedBook}
        historyEntry={selectedBookEntry}
        matchPercentage={selectedBookMatch}
        onClose={() => setSelectedBook(null)}
        onSelectBook={(book) => setSelectedBook(book)}
        onSetStatus={handleSetStatus}
        onRateBook={handleRateBook}
      />
    </div>
  );
}
