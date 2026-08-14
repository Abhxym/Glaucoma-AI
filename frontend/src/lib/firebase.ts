import { initializeApp, getApps, getApp } from "firebase/app";
import { getAuth } from "firebase/auth";
import { getFirestore } from "firebase/firestore";
import { getStorage } from "firebase/storage";

const firebaseConfig = {
  apiKey: "AIzaSyAmGs9xXWCHnayuD_Zm4tsbbWTYQFI0OTo",
  authDomain: "glaucoma-4521c.firebaseapp.com",
  projectId: "glaucoma-4521c",
  storageBucket: "glaucoma-4521c.firebasestorage.app",
  messagingSenderId: "501102848200",
  appId: "1:501102848200:web:17fb35cbc7b0cd93299dfd",
  measurementId: "G-BE0FHKXNVE"
};

// Initialize Firebase (singleton pattern for Next.js SSR)
const app = !getApps().length ? initializeApp(firebaseConfig) : getApp();
const auth = getAuth(app);
const db = getFirestore(app);
const storage = getStorage(app);

export { app, auth, db, storage };
