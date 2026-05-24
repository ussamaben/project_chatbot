// src/app/app.module.ts

import { NgModule } from '@angular/core';
import { BrowserModule } from '@angular/platform-browser';
import { BrowserAnimationsModule } from '@angular/platform-browser/animations'; // Important pour CDK DragDrop
import { HttpClientModule } from '@angular/common/http'; // Pour que le service fonctionne
import { FormsModule } from '@angular/forms'; // Pour [(ngModel)]
import { DragDropModule } from '@angular/cdk/drag-drop'; // Pour cdkDrag

// Importer vos composants
import { AppComponent } from './app.component';
import { ChatbotComponent } from './chatbot/chatbot.component';

@NgModule({
  // On déclare ici tous les composants qui appartiennent à ce module
  declarations: [
    AppComponent,
    ChatbotComponent // <-- On déclare le Chatbot ici
  ],
  // On importe ici toutes les fonctionnalités externes nécessaires
  imports: [
    BrowserModule,
    BrowserAnimationsModule,
    HttpClientModule,
    FormsModule,
    DragDropModule
  ],
  providers: [],
  // On indique le composant racine de l'application
  bootstrap: [AppComponent]
})
export class AppModule { }