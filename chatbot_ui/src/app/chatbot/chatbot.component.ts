// src/app/components/chatbot/chatbot.component.ts

import { Component, ViewChild, ElementRef, AfterViewChecked } from '@angular/core';
import { ChatbotService, SimpleChatResponse } from '../services/chatbot.service';

interface ChatMessage {
  sender: 'user' | 'bot';
  text: string;
}

@Component({
  selector: 'app-chatbot',
  standalone: false,
  templateUrl: './chatbot.component.html',
  // MODIFIÉ : Ajout du lien vers le fichier CSS
  styleUrls: ['./chatbot.component.css'] 
})
export class ChatbotComponent implements AfterViewChecked {
  // --- NOUVEAUTÉ : Références aux éléments du template ---
  @ViewChild('chatBody') private chatBodyContainer!: ElementRef;
  @ViewChild('chatbotIcon') private chatbotIconRef!: ElementRef<HTMLDivElement>;
  @ViewChild('chatWindow') private chatWindowRef!: ElementRef<HTMLDivElement>;

  // Le reste des propriétés ne change pas
  userQuestion: string = '';
  messages: ChatMessage[] = [];
  isLoading: boolean = false;
  chatOpen: boolean = false;
  hasNewMessage: boolean = false;

  constructor(private chatbotService: ChatbotService) { }

  ngAfterViewChecked() {
    this.scrollToBottom();
  }

  private scrollToBottom(): void {
    try {
      if (this.chatBodyContainer) {
        this.chatBodyContainer.nativeElement.scrollTop = this.chatBodyContainer.nativeElement.scrollHeight;
      }
    } catch(err) { /* Ignore */ }
  }

  // --- CHANGEMENT CLÉ : La méthode qui ouvre/ferme le chat ---
  toggleChat(): void {
    // Si on s'apprête à OUVRIR la fenêtre, on met à jour sa position
    if (!this.chatOpen) {
      this.updateWindowPosition();
    }
    
    this.chatOpen = !this.chatOpen;
    if (this.chatOpen) {
      this.hasNewMessage = false;
    }
  }

  // --- NOUVEAUTÉ : La méthode qui calcule et applique la position ---
  private updateWindowPosition(): void {
    // On s'assure que les références sont bien chargées
    if (!this.chatbotIconRef || !this.chatWindowRef) {
      return;
    }
    
    const iconRect = this.chatbotIconRef.nativeElement.getBoundingClientRect();
    const windowElement = this.chatWindowRef.nativeElement;

    // Calcule l'espace disponible depuis les bords de l'écran du navigateur
    const spaceBelowIcon = window.innerHeight - iconRect.bottom;
    const spaceRightOfIcon = window.innerWidth - iconRect.right;
    
    // Positionne la fenêtre 15px au-dessus de l'icône, alignée à droite
    windowElement.style.bottom = `${spaceBelowIcon + iconRect.height + 15}px`;
    windowElement.style.right = `${spaceRightOfIcon}px`;

    // Met à jour l'origine de l'animation pour qu'elle semble venir de l'icône
    windowElement.style.transformOrigin = `calc(100% - ${iconRect.width / 2}px) calc(100% + 15px)`;
  }

  // La méthode askQuestion reste identique
  askQuestion(): void {
    if (!this.userQuestion.trim()) { return; }
    
    this.messages.push({ sender: 'user', text: this.userQuestion });
    
    const currentQuestion = this.userQuestion;
    this.userQuestion = '';
    this.isLoading = true;

    this.chatbotService.sendMessage(currentQuestion).subscribe({
      next: (response) => {
        this.messages.push({ sender: 'bot', text: response.answer });
        this.isLoading = false;
        if (!this.chatOpen) { this.hasNewMessage = true; }
      },
      error: (err) => {
        this.messages.push({ sender: 'bot', text: `Désolé, une erreur est survenue.` });
        this.isLoading = false;
        if (!this.chatOpen) { this.hasNewMessage = true; }
      }
    });
  }
} 