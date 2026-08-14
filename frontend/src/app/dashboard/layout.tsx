"use client";

import { useAuth } from "@/context/AuthContext";
import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { LogOut, LayoutDashboard, User, Activity } from "lucide-react";
import { auth } from "@/lib/firebase";

export default function DashboardLayout({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!loading && !user) {
      router.push("/");
    }
  }, [user, loading, router]);

  if (loading || !user) {
    return <div className="min-h-screen flex items-center justify-center bg-[var(--color-background)]">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-500"></div>
    </div>;
  }

  const handleLogout = async () => {
    await auth.signOut();
    router.push("/");
  };

  return (
    <div className="min-h-screen bg-[var(--color-background)] flex flex-col selection:bg-black selection:text-white font-sans">
      {/* Top Navigation */}
      <header className="bg-white border-b border-black/10 sticky top-0 z-40 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-8 h-20 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="bg-black text-white p-2 rounded-lg shadow-md">
              <Activity className="w-5 h-5" />
            </div>
            <h1 className="text-xl font-extrabold text-[var(--color-text-main)] tracking-tight">GlaucomaAI <span className="font-medium text-[var(--color-text-muted)] ml-2 border-l border-black/10 pl-2">Clinical Portal</span></h1>
          </div>
          
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2 text-sm text-[var(--color-text-main)] font-semibold bg-black/5 px-3 py-1.5 rounded-full border border-black/5">
              <User className="w-4 h-4" />
              <span>{user.email}</span>
            </div>
            <button 
              onClick={handleLogout}
              className="text-[var(--color-text-muted)] hover:text-black transition-colors flex items-center gap-2 text-sm font-bold bg-white border border-black/10 px-4 py-2 rounded-lg hover:bg-black/5 shadow-sm"
            >
              <LogOut className="w-4 h-4" />
              Sign Out
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl mx-auto w-full px-8 py-10">
        {children}
      </main>
    </div>
  );
}
