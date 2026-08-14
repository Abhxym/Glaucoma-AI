"use client";

import { useState, useEffect } from "react";
import { useAuth } from "@/context/AuthContext";
import { db } from "@/lib/firebase";
import { collection, query, where, getDocs, addDoc, serverTimestamp } from "firebase/firestore";
import { useRouter } from "next/navigation";
import { Plus, Users, ChevronRight, Activity, TrendingUp } from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

interface Patient {
  id: string;
  name: string;
  dob: string;
  gender: string;
}

export default function DashboardPage() {
  const { user } = useAuth();
  const router = useRouter();
  const [patients, setPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState(true);
  const [stats, setStats] = useState({ totalScans: 0, glaucoma: 0, normal: 0 });
  
  // New Patient Form
  const [showNewPatient, setShowNewPatient] = useState(false);
  const [newName, setNewName] = useState("");
  const [newDob, setNewDob] = useState("");
  const [newGender, setNewGender] = useState("Male");
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    if (user) fetchPatients();
  }, [user]);

  const fetchPatients = async () => {
    if (!user) return;
    try {
      const q = query(collection(db, "patients"), where("doctor_uid", "==", user.uid));
      const snapshot = await getDocs(q);
      const pats: Patient[] = snapshot.docs.map(doc => ({
        id: doc.id,
        ...doc.data()
      } as Patient));
      setPatients(pats);

      // Fetch global stats for doctor
      const sq = query(collection(db, "scans"), where("doctor_uid", "==", user.uid));
      const sSnap = await getDocs(sq);
      let g = 0, n = 0;
      sSnap.docs.forEach(d => {
        if (d.data().diagnosis === "Glaucoma") g++;
        else n++;
      });
      setStats({ totalScans: sSnap.size, glaucoma: g, normal: n });

    } catch (err) {
      console.error("Error fetching patients:", err);
    } finally {
      setLoading(false);
    }
  };

  const handleAddPatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user) return;
    setErrorMsg("");
    
    try {
      const docRef = await addDoc(collection(db, "patients"), {
        doctor_uid: user.uid,
        name: newName,
        dob: newDob,
        gender: newGender,
        createdAt: serverTimestamp()
      });
      
      setPatients([...patients, { id: docRef.id, name: newName, dob: newDob, gender: newGender }]);
      setShowNewPatient(false);
      setNewName(""); setNewDob(""); setNewGender("Male");
    } catch (err: any) {
      console.error("Error adding patient:", err);
      setErrorMsg(err.message || "Unknown error occurred while saving to Firestore.");
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-end border-b border-black/10 pb-6">
        <div>
          <h2 className="text-3xl font-extrabold text-[var(--color-text-main)] tracking-tight">Patient Roster</h2>
          <p className="text-[var(--color-text-muted)] mt-2 font-medium">Manage your clinical cases and monitor AI insights.</p>
        </div>
        <button 
          onClick={() => setShowNewPatient(true)}
          className="bg-black hover:bg-neutral-800 text-white px-5 py-2.5 rounded-xl flex items-center gap-2 text-sm font-bold transition-all shadow-md hover:shadow-lg hover:-translate-y-0.5"
        >
          <Plus className="w-4 h-4" /> New Patient
        </button>
      </div>

      {showNewPatient && (
        <div className="bg-[var(--color-surface)] border border-[var(--color-border)] rounded-xl p-6 shadow-sm">
          <h3 className="text-lg font-medium text-[var(--color-text-main)] mb-4">Add New Patient</h3>
          {errorMsg && (
            <div className="bg-red-500/10 border border-red-500/50 text-red-400 text-sm p-3 rounded-lg mb-4">
              {errorMsg}
            </div>
          )}
          <form onSubmit={handleAddPatient} className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="md:col-span-2">
              <label className="block text-xs text-[var(--color-text-muted)] mb-1 uppercase tracking-wider">Full Name</label>
              <input required type="text" value={newName} onChange={e => setNewName(e.target.value)} className="w-full bg-[var(--color-background)] border border-[var(--color-border)] rounded-lg px-3 py-2 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500" placeholder="John Doe" />
            </div>
            <div>
              <label className="block text-xs text-[var(--color-text-muted)] mb-1 uppercase tracking-wider">Date of Birth</label>
              <input required type="date" value={newDob} onChange={e => setNewDob(e.target.value)} className="w-full bg-[var(--color-background)] border border-[var(--color-border)] rounded-lg px-3 py-2 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500" />
            </div>
            <div>
              <label className="block text-xs text-[var(--color-text-muted)] mb-1 uppercase tracking-wider">Gender</label>
              <select value={newGender} onChange={e => setNewGender(e.target.value)} className="w-full bg-[var(--color-background)] border border-[var(--color-border)] rounded-lg px-3 py-2 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500">
                <option>Male</option>
                <option>Female</option>
                <option>Other</option>
              </select>
            </div>
            <div className="md:col-span-4 flex justify-end mt-2">
              <button type="submit" className="bg-black text-white hover:bg-gray-200 px-6 py-2 rounded-lg text-sm font-medium transition-colors">
                Save Patient
              </button>
            </div>
          </form>
        </div>
      )}

      {loading ? (
        <div className="py-12 text-center text-[var(--color-text-muted)]">Loading dashboard...</div>
      ) : patients.length === 0 ? (
        <div className="bg-white border border-black/10 border-dashed rounded-2xl p-16 text-center flex flex-col items-center shadow-sm">
          <Users className="w-16 h-16 text-black/20 mb-6" />
          <h3 className="text-xl font-bold text-[var(--color-text-main)] mb-2">No patients found</h3>
          <p className="text-sm text-[var(--color-text-muted)] mb-6 max-w-sm">Get started by adding your first patient to begin tracking their glaucoma progression.</p>
          <button onClick={() => setShowNewPatient(true)} className="text-black hover:text-gray-600 text-sm font-bold underline underline-offset-4 decoration-2">Add First Patient</button>
        </div>
      ) : (
        <div className="space-y-8">
          {/* Global Analytics Section */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-1 grid grid-rows-2 gap-4">
              <div className="bg-white border border-black/5 rounded-2xl p-6 flex flex-col justify-center shadow-sm relative overflow-hidden">
                <div className="absolute top-0 right-0 p-4 opacity-5">
                  <Activity className="w-24 h-24" />
                </div>
                <div className="flex items-center gap-2 text-black/60 mb-2 relative z-10">
                  <Activity className="w-4 h-4 text-black" />
                  <span className="text-xs font-bold uppercase tracking-widest">Total Scans Processed</span>
                </div>
                <div className="text-5xl font-extrabold text-[var(--color-text-main)] tracking-tight relative z-10">{stats.totalScans}</div>
              </div>
              <div className="bg-white border border-black/5 rounded-2xl p-6 flex flex-col justify-center shadow-sm relative overflow-hidden">
                <div className="absolute top-0 right-0 p-4 opacity-5 text-red-500">
                  <TrendingUp className="w-24 h-24" />
                </div>
                <div className="flex items-center gap-2 text-black/60 mb-2 relative z-10">
                  <TrendingUp className="w-4 h-4 text-red-500" />
                  <span className="text-xs font-bold uppercase tracking-widest">Glaucoma Cases</span>
                </div>
                <div className="text-5xl font-extrabold text-red-500 tracking-tight relative z-10">{stats.glaucoma}</div>
                <div className="text-xs font-semibold text-red-500/60 mt-2 relative z-10">{(stats.totalScans > 0 ? (stats.glaucoma / stats.totalScans * 100) : 0).toFixed(1)}% of all scans</div>
              </div>
            </div>
            
            <div className="lg:col-span-2 bg-white border border-black/5 rounded-2xl p-6 shadow-sm">
              <h3 className="text-xs font-bold text-black/60 uppercase tracking-widest mb-6">Diagnosis Distribution</h3>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={[{ name: 'Glaucoma', count: stats.glaucoma }, { name: 'Normal', count: stats.normal }]} layout="vertical" margin={{ top: 0, right: 30, left: 20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#333750" horizontal={false} />
                    <XAxis type="number" stroke="var(--color-text-muted)" fontSize={12} />
                    <YAxis dataKey="name" type="category" stroke="var(--color-text-muted)" fontSize={12} width={80} />
                    <Tooltip contentStyle={{ backgroundColor: '#f4f4f5', borderColor: '#d4d4d8', color: '#1a1c24' }} cursor={{ fill: '#e4e4e7' }} />
                    <Bar dataKey="count" fill="#000000" radius={[0, 4, 4, 0]} barSize={30} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="pt-4">
            <h3 className="text-xl font-extrabold text-[var(--color-text-main)] mb-6 flex items-center gap-2">
              <Users className="w-5 h-5 text-[var(--color-text-muted)]" /> Active Patients
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
              {patients.map(patient => (
                <div 
                  key={patient.id} 
                  onClick={() => router.push(`/dashboard/patient/${patient.id}`)}
                  className="bg-white border border-black/5 hover:border-black/20 hover:shadow-xl hover:-translate-y-1 transition-all duration-300 cursor-pointer rounded-2xl p-6 group relative overflow-hidden"
                >
                  <div className="absolute top-0 left-0 w-full h-1 bg-black opacity-0 group-hover:opacity-100 transition-opacity"></div>
                  <div className="flex justify-between items-start mb-6">
                    <div>
                      <h3 className="text-xl font-bold text-[var(--color-text-main)] tracking-tight">{patient.name}</h3>
                      <div className="flex gap-2 text-xs font-semibold text-[var(--color-text-muted)] mt-1.5 uppercase tracking-wider">
                        <span>{patient.gender}</span>
                        <span className="text-black/20">•</span>
                        <span>DOB {patient.dob}</span>
                      </div>
                    </div>
                    <div className="w-10 h-10 rounded-full bg-black/5 flex items-center justify-center group-hover:bg-black group-hover:text-white transition-colors transform group-hover:scale-110">
                      <ChevronRight className="w-5 h-5 text-black/40 group-hover:text-white" />
                    </div>
                  </div>
                  <div className="flex items-center gap-2 text-xs font-bold text-black/50 bg-black/5 py-2.5 px-4 rounded-lg uppercase tracking-wider group-hover:bg-black/10 transition-colors">
                    <Activity className="w-3.5 h-3.5" />
                    Open Profile
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
